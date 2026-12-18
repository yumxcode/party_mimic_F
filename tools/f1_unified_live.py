"""Incremental F1 reference for a 50 Hz external-goal control loop.

Construct ``LiveReference(runtime, clips=[run_path, charleston_path])`` once;
then call ``tick(f, event)`` once per actual control tick, starting at zero.
Events have the offline action fields (cmd, play/mode/exit, release, label),
without a timeline or timestamp. Clip assets are prepared at construction,
not queued for playback. Paths in play requests must match prepared paths.
There is no loading, resampling, fallback clip or policy/physics state here.

At tick f the prefix through f+K is already committed (startup primes 0..K
at stand). Input can affect only the new tail pose f+K+1. This pose is also
used in the central velocity of f+K in goal(f), so the goal can respond this
very tick even though the earliest affected *pose* is K+1 ticks away. Never
rewrite an exposed goal, pad the horizon, or reset/recompile the prefix.

Play/release are checked against the state at that first uncommitted pose,
not the source currently visible to the tracker. A busy play/release is
rejected, not silently delayed; chaining is possible at the first frame
after a clip endpoint. A rejected input leaves the tick unspent: the caller
can call tick(f) (or retry with a valid event) on that same control tick.
Commands received during clip ownership update only the saved walk target;
only the newest unapplied command survives. Scheduling receipts are returned
on arrival, actual reference effects with the frame on which they occur.

Space owned by the scheduler is K+2 samples, one previous double-precision
pose and constant-size source state, plus the explicitly prepared assets.
There is no growing trace, queue, or generated-history archive. This is a
single-owner synchronous API; the caller owns the clock and any logging.
Memory used internally by the supplied LocoGen runtime is separate.
Malformed input is recoverable; an unexpected source failure is fail-stop
(no retry against a potentially partly advanced runtime).
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

if __package__:
    from . import f1_unified_command as uc
    from . import f1_ref_stream as rs
else:
    import f1_unified_command as uc
    import f1_ref_stream as rs

DT = rs.CONTROL_DT


class InputRejected(ValueError):
    """No reference, source state or clock advancement was made for this input."""


@dataclass(frozen=True)
class ScheduledInput:
    requested_f: int
    scheduled_f: int

    @property
    def latency_frames(self):
        return self.scheduled_f - self.requested_f

    @property
    def latency_s(self):
        return self.latency_frames * DT


@dataclass(frozen=True)
class LiveTick:
    f: int
    root_p: np.ndarray
    root_quat: np.ndarray
    root_R: np.ndarray  # current reference anchor for D2 observation
    q: np.ndarray
    root_v: np.ndarray  # world linear velocity, e.g. for initial state
    root_w_local: np.ndarray
    qd: np.ndarray
    goal: np.ndarray  # flat float32 D2-compatible goal, K * 73
    info: dict
    events: tuple[dict, ...]
    scheduled: ScheduledInput | None  # receipt for the event arriving on this tick


@dataclass
class _Sample:
    p: np.ndarray
    quat: np.ndarray
    R: np.ndarray
    q: np.ndarray
    info: dict
    events: tuple[dict, ...]
    # Assigned exactly once when the right neighbour arrives.
    v: np.ndarray | None = None
    vl: np.ndarray | None = None
    wl: np.ndarray | None = None
    qd: np.ndarray | None = None


class _Clip:
    def __init__(self, path, mode, exit_policy, asset, previous):
        self.path, self.mode, self.exit_policy = str(path), mode, exit_policy
        self.p, self.R, self.q, self.contact = asset
        self.i = 0
        self.rot = uc._yaw_rotation(uc._rpy(previous[1])[2] - uc._rpy(self.R[0])[2])
        self.translation = previous[0][:2] - (self.rot @ self.p[0])[:2]

    @property
    def done(self):
        return self.i == len(self.p)

    def step(self):
        i = min(self.i, len(self.p) - 1)
        info = dict(clip=self.path, clip_frame=i, clip_frames=len(self.p),
                    exit_policy=self.exit_policy, clip_state="hold" if self.done else "playback",
                    source=self.mode, phase=None, cadence=None, effective_cmd=None)
        if not self.done:
            self.i += 1
        p = self.rot @ self.p[i]
        p[:2] += self.translation
        return (p, self.rot @ self.R[i], self.q[i],
                None if self.contact is None else self.contact[i]), info


class LiveReference:
    """A stateful compiler at the commit frontier, with one append per tick.

    ``clips`` registers exact authored 50 Hz NPZ files, without associating
    any arrival schedule with them. K=10 is the D2 tracker ABI. Other positive
    K values are supported for reference testing. A tick's arrays and trace
    data are detached from the internal state and can be retained or modified.
    """

    def __init__(self, runtime, *, clips=(), clip_dir=".", K=10, blend_s=0.6):
        self._K = uc._integer(K, "K", 1)
        if not np.isfinite(blend_s) or blend_s < DT:
            raise ValueError("blend_s must be finite and at least one control frame")
        self._blend_s = blend_s
        self._assets = {Path(path): uc._clip(Path(clip_dir) / path) for path in map(Path, clips)}
        self._walk = uc._Walk(runtime)
        self._clip = self._blend = self._previous = self._source = None
        self._target = np.zeros(3)
        self._request_f = None
        self._pending = False
        self._window = deque(maxlen=K + 2)
        self._committed = -1
        self._next_tick = 0
        self._failed = False
        for _ in range(K + 1):
            self._append({}, None)

    @property
    def K(self):
        return self._K

    @property
    def next_tick(self):
        return self._next_tick

    @property
    def committed_through(self):
        return self._committed

    @property
    def buffered_frames(self):
        return len(self._window)

    def _validate(self, f, event):
        if type(f) is not int or f != self.next_tick:
            raise InputRejected(f"expected control tick {self.next_tick}, got {f!r}")
        if event is None:
            return {}
        if not isinstance(event, Mapping):
            raise InputRejected("event must be a mapping")
        ev = dict(event)
        try:
            if "f" in ev or "t" in ev:
                raise ValueError("pass the arrival tick to tick(), not in the event")
            play = "play" in ev
            allowed = {"play", "mode", "exit", "label"} if play else {"cmd", "release", "label"}
            if not ev or ev.keys() - allowed:
                raise ValueError("invalid event fields/action")
            if "label" in ev and not isinstance(ev["label"], str):
                raise ValueError("label must be a string")
            if play:
                if ev.get("mode") not in ("run", "charleston") or ev.get("exit", "resume") not in ("resume", "hold"):
                    raise ValueError("play requires run/charleston mode and resume/hold exit")
                if self._clip is not None and not self._clip.done:
                    raise ValueError("cannot interrupt full playback at the commit frontier")
                path = Path(ev["play"])
                if path not in self._assets:
                    raise ValueError(f"clip not prepared: {path}")
                ev["play"] = path
            if "release" in ev:
                if ev["release"] is not True:
                    raise ValueError("release must be true")
                if self._clip is None or not self._clip.done:
                    raise ValueError("release requires a completed clip at the commit frontier")
            if "cmd" in ev:
                ev["cmd"] = uc._array(ev["cmd"], (3,), "command").copy()
        except (ValueError, TypeError, OverflowError) as exc:
            raise InputRejected(f"tick {f} (candidate pose {self.committed_through + 1}): {exc}") from exc
        return ev

    def _append(self, ev, arrived):
        f = self.committed_through + 1
        old_clip = self._clip
        reason, log = None, []

        def effective(kind, requested, **fields):
            latency = f - requested
            log.append(dict(event=kind, requested_f=requested, effective_f=f,
                            latency_frames=latency, latency_s=latency * DT, **fields))

        if "label" in ev:
            effective("label", arrived, label=ev["label"])
        if "cmd" in ev:
            if self._pending:
                effective("command_superseded", self._request_f, superseded_by_f=arrived)
            self._target, self._request_f, self._pending = ev["cmd"], arrived, True
        if "play" in ev:
            path = ev["play"]
            self._clip = _Clip(path, ev["mode"], ev.get("exit", "resume"), self._assets[path], self._previous)
            reason = "play"
        elif ev.get("release"):
            self._clip, reason = None, "release"
        elif old_clip is not None and old_clip.done and old_clip.exit_policy == "resume":
            self._clip, reason = None, "clip_complete"

        if self._clip is not None:
            raw, info = self._clip.step()
        else:
            raw, info = self._walk.step(self._target, self._previous, reentry=old_clip is not None)
            # A runtime may reuse its output buffers between calls.
            p, R, q, contact = raw
            raw = p, R, q.copy(), contact.copy()
            if self._pending:
                effective("command_to_generator", self._request_f, source=info["source"], target=self._target.tolist())
                self._pending = False

        source = info["source"]
        if reason or source != self._source:
            if reason in ("play", "release"):
                requested = arrived
            elif reason or self._request_f is None:
                requested = f  # internal startup or natural clip exit
            else:
                requested = self._request_f
            effective("switch", requested, path=[self._source, source], reason=reason or "command_mode",
                      from_clip=old_clip.path if old_clip is not None else None,
                      to_clip=self._clip.path if self._clip is not None else None)
            self._blend = (uc._Blend(f, self._previous, raw, self._blend_s)
                           if self._previous is not None else None)
        self._source = source
        pose, weight = self._blend.apply(f, raw) if self._blend is not None else (raw, 0.0)
        if weight == 0:
            self._blend = None
        self._previous = pose
        p, R, q, contact = pose
        info.update(f=f, command_target=self._target.tolist(), locogen_next_phase=self._walk.phase,
                    locogen_cadence_state=self._walk.cadence, blend_weight=weight,
                    contact=None if contact is None else contact.tolist(),
                    contact_raw=None if raw[3] is None else raw[3].tolist())
        quat = rs.mat_to_quat(R).astype(np.float32)
        if quat[0] < 0:
            quat *= -1
        sample = _Sample(p.astype(np.float32), quat, rs.quat_to_mat(quat), q.astype(np.float32), info, tuple(log))
        self._window.append(sample)
        if f > 0:
            cur = self._window[-2]
            lo = self._window[-3] if f > 1 else cur
            dt = np.float32(2 * DT if f > 1 else DT)
            cur.v = (sample.p - lo.p) / dt
            cur.qd = (sample.q - lo.q) / dt
            w = (rs.so3_log(sample.R @ lo.R.T) / float(dt)).astype(np.float32)
            cur.vl = (cur.R.T @ cur.v).astype(np.float32)
            cur.wl = (cur.R.T @ w).astype(np.float32)
        self._committed = f

    def tick(self, f: int, event: Mapping | None = None) -> LiveTick:
        """Accept an optional input on the next control tick and return its goal."""
        if self._failed:
            raise RuntimeError("live reference stopped after a source failure")
        ev = self._validate(f, event)
        receipt = ScheduledInput(f, self.committed_through + 1) if ev else None
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                self._append(ev, f)
                cur = self._window[0]
                # Only the unfinalized tail's *pose* is needed, via its effect on
                # the previous sample. The goal uses the K finalized neighbours.
                rows = tuple(islice(self._window, self.K + 1))
                arrays = [np.stack([getattr(row, key) for row in rows]) for key in ("p", "R", "vl", "wl", "q", "qd")]
                goal = rs.goal_from_arrays(*arrays, 0, self.K, self.K)
                result = LiveTick(f, cur.p.copy(), cur.quat.copy(), cur.R.copy(), cur.q.copy(),
                                  cur.v.copy(), cur.wl.copy(), cur.qd.copy(), goal, cur.info, cur.events, receipt)
        except Exception:
            self._failed = True
            raise
        self._next_tick += 1
        return result
