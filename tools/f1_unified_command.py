#!/usr/bin/env python3
"""Compile a fixed 50 Hz F1 command plan for an independent CPU tracker.

    python tools/f1_unified_command.py --generator locogen.onnx \
        --timeline plan.json --out reference.npz --trace trace.json

Plan: {"frames": N, "events": [...]}; "duration" in seconds is an alternative
to "frames". Each event has a unique "f" (or "t" in seconds, rounded to a
frame) and optionally a "label". Actions are:

* {"cmd": [vx, vy, wz]}: body-heading command for LocoGen. Nonzero means walk
  (including turn-in-place); zero slews to a stop, then selects stand. No auto
  run threshold. While a clip owns the reference, only the latest command is
  saved for eventual reentry, never used to change clip speed.
* {"mode": "run"|"charleston", "play": "motion.npz", "exit": "resume"|"hold"}:
  consume the entire authored 50 Hz PartyMimic root/joint reference, frames
  0 through N-1, at native speed. Resume is the default. Hold repeats the
  endpoint as the raw target until release or another play (any remaining
  blend still decays). Either exit permits chaining a new
  clip on the first frame after the endpoint (or later while held).
* {"release": true, "cmd": [vx, vy, wz]}: explicitly resume after playback
  (command optional). Neither release nor play may interrupt a clip. A plan
  ending in the middle of playback is an error; ending on its final frame is
  allowed. A change of source reanchors at the previous emitted XY/yaw, blends
  joints/height/tilt, and never requests a physics or policy reset.

On reentry the walk oscillator resumes at its next unconsumed phase with
cadence retained; the command slew restarts from zero (no clip-speed feedback).
The aligned reentry pose consumes no planar displacement. Stand pauses phase.
Contact is diagnostic only. Generated contact comes from ONNX; clip contact
is optional authored ``contact`` (N,2, L/R). Missing contact is null, not a
claim of flight or stance. Known contacts blend across source changes.

The NPZ contains root_p, root_quat (wxyz), q, joint_names, and fps.
Load the three arrays directly into a finite RefStream, in one append, without
resampling, and track from frame 0 to the end as one episode. Finite goals
clamp at the end. Switch latency is schedule-to-effective-reference latency,
not tracking/settling time or live input latency. A queued command's latency
ends when the generator sees the target; see effective_cmd for applied slew.
In a live implementation
goal(f) needs through f+K+1 and already committed lookahead cannot be treated
as ungenerated; this offline compiler does not implement that contract.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

if __package__:
    from . import f1_locogen as lg
    from . import f1_ref_stream as rs
else:
    import f1_locogen as lg
    import f1_ref_stream as rs


DT = rs.CONTROL_DT
ACC = np.array([1.0, 0.8, 2.0])  # m/s², m/s², rad/s²
CADENCE_SLEW = 2.0  # steps/s²


@lru_cache(maxsize=1)
def _joint_names():
    # Read the tracker order without importing simulator/training dependencies.
    path = Path(__file__).resolve().parents[1] / "src/partymimic/f1/f1_constants.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "F1_JOINT_NAMES" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise ValueError(f"missing F1_JOINT_NAMES in {path}")


def _yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rpy(R):
    return np.array([np.arctan2(R[2, 1], R[2, 2]),
                     np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])),
                     np.arctan2(R[1, 0], R[0, 0])])


def _rotation(roll, pitch, yaw):
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    return _yaw_rotation(yaw) @ np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])


def _array(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite array of shape {shape}, got {a.shape}")
    return a


def _contact(value, shape):
    a = _array(value, shape, "contact")
    if np.any((a < 0) | (a > 1)):
        raise ValueError("contact must be in [0, 1]")
    return a


def _clip(path):
    # Unlike load_motion_npz, do not resample a 50 Hz file: floating point
    # duration rounding there can discard its final authored sample.
    with np.load(path, allow_pickle=False) as data:
        fps = np.asarray(data["fps"])
        if fps.size != 1 or fps.item() != 1 / DT:
            raise ValueError(f"{path}: expected authored 50 Hz reference")
        n = len(data["joint_pos"])
        if not n:
            raise ValueError(f"{path}: empty reference")
        p = _array(data["body_pos_w"][:, 0], (n, 3), "clip root position")
        quat = _array(data["body_quat_w"][:, 0], (n, 4), "clip root quaternion")
        if not np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4, rtol=0):
            raise ValueError(f"{path}: expected unit wxyz quaternions")
        q = _array(data["joint_pos"], (n, lg.N_J), "clip joints")
        if "joint_names" in data and tuple(data["joint_names"].astype(str)) != _joint_names():
            raise ValueError(f"{path}: joint order does not match F1 tracker")
        contact = _contact(data["contact"], (n, 2)) if "contact" in data else None
    return p, rs.quat_to_mat(quat), q, contact


class _Playback:
    def __init__(self, mode, path, exit_policy, previous):
        self.mode, self.path, self.exit_policy = mode, str(path), exit_policy
        self.p, self.R, self.q, self.contact = _clip(path)
        self.i = 0
        self.rot, self.translation = np.eye(3), np.zeros(2)
        if previous is not None:
            self.rot = _yaw_rotation(_rpy(previous[1])[2] - _rpy(self.R[0])[2])
            self.translation = previous[0][:2] - (self.rot @ self.p[0])[:2]

    @property
    def done(self):
        return self.i >= len(self.p)

    def step(self):
        i = min(self.i, len(self.p) - 1)
        info = {"clip": self.path, "clip_frame": i, "clip_frames": len(self.p),
                "exit_policy": self.exit_policy, "clip_state": "hold" if self.done else "playback"}
        if not self.done:
            self.i += 1
        p = self.rot @ self.p[i]
        p[:2] += self.translation
        return (p, self.rot @ self.R[i], self.q[i], None if self.contact is None else self.contact[i]), info


class _Walk:
    def __init__(self, runtime):
        self.runtime = runtime
        self.phase = self.cadence = self.yaw = 0.0
        self.xy, self.cmd = np.zeros(2), np.zeros(3)

    def step(self, target, previous, reentry):
        if reentry:
            self.xy = previous[0][:2].copy()
            self.yaw = _rpy(previous[1])[2]
            self.cmd.fill(0)
        elif previous is not None:
            self.cmd += np.clip(target - self.cmd, -ACC * DT, ACC * DT)
            self.yaw = (self.yaw + self.cmd[2] * DT + np.pi) % (2 * np.pi) - np.pi
            self.xy += (_yaw_rotation(self.yaw)[:2, :2] @ self.cmd[:2]) * DT
        mode = "walk" if self.cmd.any() or target.any() else "stand"
        if not reentry:
            speed = float(np.linalg.norm(self.cmd[:2]))
            cadence = float(self.runtime.cadence_for(mode, speed)) if mode == "walk" else 0.0
            if not np.isfinite(cadence) or cadence < 0:
                raise ValueError("invalid LocoGen cadence")
            self.cadence += float(np.clip(cadence - self.cadence, -CADENCE_SLEW * DT, CADENCE_SLEW * DT))
        phase = self.phase
        out = self.runtime.step(phase, self.cadence, self.cmd, mode)
        if mode == "walk":
            self.phase = (phase + self.cadence * DT / 2) % 1  # cadence is steps/s, phase is cycles
        body = _array([out["z"], out["roll"], out["pitch"]], (3,), "LocoGen height/tilt")
        pose = (np.r_[self.xy, body[0]], _rotation(body[1], body[2], self.yaw),
                _array(out["q"], (lg.N_J,), "LocoGen joints"), _contact(out["contact"], (2,)))
        return pose, {"source": mode, "phase": phase, "cadence": self.cadence,
                      "effective_cmd": self.cmd.tolist()}


class _Blend:
    """Critically damped inertial offsets; never offset XY or yaw."""

    def __init__(self, f, previous, incoming, seconds):
        p0, R0, q0, self.contact = previous
        p, R, q, _ = incoming
        self.f, self.rate = f, 4.74 * DT / seconds  # ~5% residual at seconds
        self.dq, self.dz = q0 - q, p0[2] - p[2]
        self.tilt = (_rpy(R0)[:2] - _rpy(R)[:2] + np.pi) % (2 * np.pi) - np.pi

    def apply(self, f, pose):
        u = (f - self.f) * self.rate
        if u >= 40:
            return pose, 0.0
        weight = float((1 + u) * np.exp(-u))
        p, R, q, contact = pose
        p = p.copy()
        p[2] += self.dz * weight
        rpy = _rpy(R)
        rpy[:2] += self.tilt * weight
        if contact is not None and self.contact is not None:
            contact = contact * (1 - weight) + self.contact * weight
        return (p, _rotation(*rpy), q + self.dq * weight, contact), weight


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name}: expected integer >= {minimum}")
    return value


def _frame_time(seconds):
    if type(seconds) not in (int, float) or not np.isfinite(seconds) or seconds < 0:
        raise ValueError("expected finite nonnegative seconds")
    return round(seconds / DT)


def _schedule(timeline):
    if ("frames" in timeline) == ("duration" in timeline):
        raise ValueError("plan needs exactly one of frames/duration")
    n = timeline["frames"] if "frames" in timeline else _frame_time(timeline["duration"])
    n = _integer(n, "frames", 1)
    events = {}
    for event in timeline["events"]:
        if ("f" in event) == ("t" in event):
            raise ValueError("event needs exactly one of f/t")
        f = _integer(event["f"], "event f") if "f" in event else _frame_time(event["t"])
        if f >= n or f in events:
            raise ValueError(f"event frame {f} is outside the plan or duplicated")
        allowed = {"f", "t", "label"}
        if "play" in event:
            allowed |= {"play", "mode", "exit"}
            if event.get("mode") not in ("run", "charleston") or event.get("exit", "resume") not in ("resume", "hold"):
                raise ValueError(f"frame {f}: play requires run/charleston mode and resume/hold exit")
        else:
            allowed |= {"cmd", "release"}
            if "release" in event and event["release"] is not True:
                raise ValueError(f"frame {f}: release must be true")
            if "cmd" in event:
                _array(event["cmd"], (3,), "command")
        if event.keys() - allowed or not event.keys() & {"cmd", "play", "release", "label"}:
            raise ValueError(f"frame {f}: invalid event fields/action")
        events[f] = event
    return n, events


@dataclass
class CompiledPlan:
    stream: rs.RefStream
    trace: dict

    def save(self, reference_path, trace_path):
        with Path(reference_path).open("wb") as ref:
            np.savez(ref, root_p=self.stream.root_p, root_quat=self.stream.root_quat, q=self.stream.q,
                     joint_names=np.array(_joint_names()), fps=1 / DT)
        Path(trace_path).write_text(json.dumps(self.trace, allow_nan=False))


def compile_plan(runtime, timeline, *, clip_dir=".", K=10, blend_s=0.6):
    """Compile once; runtime implements LocoGenRuntime's step/cadence_for API."""
    K = _integer(K, "K", 1)
    if not np.isfinite(blend_s) or blend_s < DT:
        raise ValueError("blend_s must be finite and at least one control frame")
    n, events = _schedule(timeline)
    walk, clip, blend = _Walk(runtime), None, None
    previous, source = None, None
    target = np.zeros(3)
    request_f, pending = None, False
    poses, frames, log = [], [], []

    def effective(kind, requested, **fields):
        latency = f - requested
        log.append(dict(event=kind, requested_f=requested, effective_f=f,
                        latency_frames=latency, latency_s=latency * DT, **fields))

    for f in range(n):
        start = perf_counter_ns()
        ev = events.get(f, {})
        old_clip = clip
        reason = None
        if "label" in ev:
            log.append(dict(event="label", f=f, label=ev["label"]))
        if "cmd" in ev:
            if pending:
                log.append(dict(event="command_superseded", requested_f=request_f, superseded_f=f))
            target, request_f, pending = np.asarray(ev["cmd"], dtype=np.float64), f, True
            log.append(dict(event="command_request", requested_f=f, target=target.tolist()))

        if "play" in ev:
            if clip is not None and not clip.done:
                raise ValueError(f"frame {f}: cannot interrupt full playback")
            clip = _Playback(ev["mode"], Path(clip_dir) / ev["play"], ev.get("exit", "resume"), previous)
            reason = "play"
        elif ev.get("release"):
            if clip is None or not clip.done:
                raise ValueError(f"frame {f}: release requires a completed clip")
            clip, reason = None, "release"
        elif clip is not None and clip.done and clip.exit_policy == "resume":
            clip, reason = None, "clip_complete"

        if clip is not None:
            raw, info = clip.step()
            info.update(source=clip.mode, phase=None, cadence=None, effective_cmd=None)
        else:
            raw, info = walk.step(target, previous, reentry=old_clip is not None)
            if pending:
                effective("command_to_generator", request_f, source=info["source"], target=target.tolist())
                pending = False

        new_source = info["source"]
        if reason or new_source != source:
            trigger = f if reason or request_f is None else request_f
            effective("switch", trigger, path=[source, new_source], reason=reason or "command_mode",
                      from_clip=old_clip.path if old_clip is not None else None,
                      to_clip=clip.path if clip is not None else None)
            blend = _Blend(f, previous, raw, blend_s) if previous is not None else None
        source = new_source
        previous, weight = blend.apply(f, raw) if blend is not None else (raw, 0.0)
        p, R, q, contact = previous
        quat = rs.mat_to_quat(R)
        poses.append((p, quat, q))
        info.update(f=f, command_target=target.tolist(), locogen_next_phase=walk.phase,
                    locogen_cadence_state=walk.cadence, blend_weight=weight,
                    contact=None if contact is None else contact.tolist(),
                    contact_raw=None if raw[3] is None else raw[3].tolist(),
                    source_ms=(perf_counter_ns() - start) / 1e6)
        frames.append(info)

    if clip is not None and not clip.done:
        raise ValueError(f"plan ends before {clip.path} playback completes")
    if pending:
        log.append(dict(event="command_not_applied", requested_f=request_f, reason="plan_ended_in_clip"))
    stream = rs.RefStream(K=K, finite=True)
    start = perf_counter_ns()
    # One append avoids sliding-history eviction and stale derived arrays, and
    # computes central differences across every boundary without padding/reset.
    stream.append(*(np.stack(a) for a in zip(*poses)))
    trace = dict(reference_only=True, schedule="offline_finite", dt=DT, goal_frames=K,
                 preprocess_ms=(perf_counter_ns() - start) / 1e6, events=log, frames=frames)
    return CompiledPlan(stream, trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", required=True, help="LocoGen ONNX with adjacent metadata JSON")
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--goal-frames", type=int, default=10)
    parser.add_argument("--blend-s", type=float, default=0.6)
    args = parser.parse_args()
    if args.out.resolve() == args.trace.resolve():
        parser.error("--out and --trace must be distinct")
    plan = compile_plan(lg.LocoGenRuntime(args.generator), json.loads(args.timeline.read_text()),
                        clip_dir=args.timeline.parent, K=args.goal_frames, blend_s=args.blend_s)
    for path in (args.out, args.trace):
        path.parent.mkdir(parents=True, exist_ok=True)
    plan.save(args.out, args.trace)


if __name__ == "__main__":
    main()
