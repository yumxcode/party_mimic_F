#!/usr/bin/env python3
"""Run and score the frozen V1–V5 CPU simulation suite, or emit its plans."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import f1_unified_command as C
import f1_unified_command_recipe as R
import f1_unified_command_score as M
import f1_unified_run as Run

S, P = Run.S, Run.P


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def recipes():
    paths, counts = {}, {}
    for name, (relative, digest) in R.ASSETS.items():
        path = R.REPO / relative
        if S.sha256(path) != digest:
            raise ValueError(f"{name}: frozen reference digest mismatch: {path}")
        counts[name] = len(C._clip(path)[2])
        paths[name] = path
        if name != "run" and counts[name] != R.DANCE_FRAMES:
            raise ValueError(f"{name}: requires the complete 1016-frame Charleston")
    return paths, {"speeds": R.speed_plan(), **{
        name: R.switch_plan(paths["run"], paths[name], counts["run"]) for name in ("ref6", "m16")}}


class FrameClock(dict):
    """Time replay's actual loop via its existing frame marker."""
    def __init__(self):
        super().__init__(fell_at=None, fell_at_s=None, frames_played=0, complete=False)
        self.start, self.actor = [], []

    def update(self, **kwargs):
        if kwargs.get("stage") == "frame":
            if kwargs["attempted_frame"] != len(self.start):
                raise RuntimeError("unexpected replay frame marker")
            self.start.append(perf_counter_ns())
        super().update(**kwargs)


def validate_record(x, sim, n):
    if (sim.get("complete") is not True or sim.get("frames_played") != n or n < 2
            or not np.array_equal(x["frames"], np.arange(n))
            or x["time"].shape != (n,) or not np.allclose(x["time"], np.arange(n)*R.DT, rtol=0, atol=1e-8)):
        raise ValueError("incomplete or discontinuous control record")
    steps = np.arange(1, (n-1)*4+1)
    if (not np.array_equal(x["sub_frame"], (steps+3)//4) or not np.array_equal(x["sub_step"], (steps-1)%4+1)
            or x["sub_time"].shape != steps.shape or not np.allclose(x["sub_time"], steps*.005, rtol=0, atol=1e-8)):
        raise ValueError("incomplete or discontinuous physics record")
    S.finite("simulation record", *(a for a in x.values() if a.dtype.kind in "fci"))


def replay(reference, sess, folder, *, timed=False):
    folder.mkdir(exist_ok=True)
    sim, rows, subs = FrameClock(), [], []
    path = folder / "rollout.npz"
    prep_start = perf_counter_ns()
    d, info = S.load_reference(reference)
    prep_ms = (perf_counter_ns()-prep_start)/1e6
    sim.update(**info)
    query = P.onnx_policy(sess)

    def policy(o, g):
        t = perf_counter_ns()
        a = query(o, g)
        sim.actor.append((perf_counter_ns()-t)/1e6)
        return a

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            Run.replay(d, policy if timed else query, rows, subs, sim, history_length=P.history_length(sess))
    except Exception as exc:
        sim.update(error=repr(exc))
        raise
    finally:
        try:
            Run.outputs(path, rows, subs, sim)
        finally:
            sim["success"] = sim["complete"] and sim["fell_at"] is None and "error" not in sim
            write(folder / "sim.json", sim)
    with np.load(path, allow_pickle=False) as trace:
        x = dict(trace)
    validate_record(x, sim, info["frames_total"])
    timing = None
    if timed:
        # f -> f+1 includes observations, FK/load, inference, record work,
        # and all four steps. Terminal inference has no action application.
        if len(sim.start) != len(d["q"]) or len(sim.actor) != len(sim.start):
            raise ValueError("missing paired CPU timing records")
        timing = (np.diff(sim.start)/1e6, np.array(sim.actor), prep_ms)
    return x, sim, timing


def compile_session(runtime, timeline, folder):
    plan = C.compile_plan(runtime, timeline, K=S.K, blend_s=R.BLEND_S)
    stream_path = folder / "stream.npz"
    plan.save(stream_path, folder / "compiler_trace.json")
    # Runner takes native PartyMimic NPZ and uses D2 velocity/goal preprocessing.
    path = folder / "reference.npz"
    with np.load(stream_path, allow_pickle=False) as x:
        np.savez(path, fps=R.FPS, joint_names=x["joint_names"], body_pos_w=x["root_p"][:, None],
                 body_quat_w=x["root_quat"][:, None], joint_pos=x["q"])
    validate_compiler(timeline, plan.trace)
    return path, plan.trace


def validate_compiler(timeline, trace):
    n = timeline["frames"]
    fr, events = trace["frames"], trace["events"]
    if (len(fr) != n or trace["dt"] != R.DT or [r["f"] for r in fr] != list(range(n))
            or any(r["source"] not in ("walk", "stand", "run", "charleston") for r in fr)):
        raise ValueError("missing or misaligned compiler frames")
    expected = [(e["f"], e["cmd"]) for e in timeline["events"] if "cmd" in e]
    requested = [(e["requested_f"], e["target"]) for e in events if e["event"] == "command_request"]
    applied = [(e["effective_f"], e["target"]) for e in events if e["event"] == "command_to_generator"]
    if requested != expected or applied != expected:
        raise ValueError("external commands not consumed in the recipe order")


def validate_playback(fr, span):
    a, b, source, clip = (span[k] for k in ("lo", "hi", "mode", "clip"))
    for i, r in enumerate(fr[a:b]):
        if (r["source"] != source or r.get("clip") != clip or r.get("clip_frame") != i
                or r.get("clip_frames") != b-a or r.get("clip_state") != "playback"):
            raise ValueError(f"{span['label']}: missing or wrong authored frame {i}")
    if len(fr[a:b]) != b-a or (source == "charleston" and b-a != R.DANCE_FRAMES):
        raise ValueError(f"{span['label']}: incomplete authored playback")


def feet(x):
    from work.d2.tools import check_motion_f1 as G
    corners = np.array([G.FOOT_CORNERS[k] for k in ("left", "right")])
    out = {}
    for prefix in ("", "ref_"):
        p, r = (x[prefix+k] for k in ("foot", "foot_R"))
        c = p[:, :, None] + np.einsum("nsij,skj->nski", r, corners)
        out[prefix+"sole_min"] = c[..., 2].min(axis=2) - G.FOOT_SPHERE_R
    return out


def flight(z, lo, hi):
    good = M.runs((z[lo:hi] > .03).all(1), 2)
    return dict(pct=100*sum(b-a for a, b in good)/(hi-lo), runs=[[a+lo, b+lo] for a, b in good])


def motion_slice(x, a, b, path, ref=False):
    p = "ref_" if ref else ""
    np.savez(path, joint_pos=x[p+"q"][a:b], joint_names=x["joint_names"], body_names=x["body_names"][:1],
             body_pos_w=x[p+"root_pos"][a:b, None], body_quat_w=x[p+"root_quat"][a:b, None], fps=R.FPS)


def geometry(x, span, folder, sim, skill):
    from f1_unified_fixed_gates import gait_metrics, score

    a, b, label = (span[k] for k in ("lo", "hi", "label"))
    folder = folder / label
    folder.mkdir()
    ref, motion, geom = (folder / s for s in ("reference.npz", "motion.npz", "geometry.json"))
    motion_slice(x, a, b, ref, ref=True)
    motion_slice(x, a, b, motion)
    # The frozen D2 checker expects a sibling copy of the vendor limits JSON
    # which is only checked in at repository root. Bind that fallback in an
    # isolated process without editing either checker or copying into D2.
    adapter = ("from pathlib import Path; from work.d2.tools import check_motion_f1 as g; "
               "g.URDF_LIMITS_JSON = g.URDF_LIMITS_JSON if g.URDF_LIMITS_JSON.is_file() "
               "else Path('assets/f1/f1_urdf_limits.json'); g.main()")
    cmd = [sys.executable, "-c", adapter, "--npz", str(motion),
           "--stance_min_frames", "8" if skill == "charleston" else "5", "--json_out", str(geom)]
    if skill == "walk":
        cmd += ["--gate7_mode", "loaded", "--pitch_lim", "15", "--roll_lim", "10",
                "--loaded_head_frac", "0.15", "--loaded_tail_frac", "0.25"]
    proc = subprocess.run(cmd, cwd=R.REPO, capture_output=True, text=True)
    (folder / "geometry.log").write_text(proc.stdout+proc.stderr)
    if proc.returncode not in (0, 1, 2) or not geom.is_file():
        raise RuntimeError(f"missing geometry report: {folder}")
    geom_data = json.loads(geom.read_text())
    result = score(skill, False, sim, geom_data, gait_metrics(motion), gait_metrics(ref))
    if skill == "charleston":
        # The legacy checker falls back to raw contact when stable stance is
        # insufficient. That fallback cannot satisfy the frozen Charleston A4.
        valid_stance = all(geom_data["foot_flatness"][side]["phase"] == "stance" for side in ("left", "right"))
        result["gates"]["A4"] = result["gates"]["A4"] and valid_stance
        result["pose_gates_pass"] = all(result["gates"].values())
    # Legacy 5-frame stance rates can be NaN; preserve missing diagnostics.
    def safe(v):
        if isinstance(v, dict):
            return {k: safe(item) for k, item in v.items()}
        if isinstance(v, (tuple, list)):
            return [safe(item) for item in v]
        return None if isinstance(v, float) and not np.isfinite(v) else v
    write(folder / "gates.json", safe(result))
    return result["gates"]


def optional_geometry(x, span, folder, sim, skill):
    try:
        return geometry(x, span, folder, sim, skill)
    except Exception as exc:
        return {"error": repr(exc)}


def skate(foot):
    """Match f1_ref_skate.py's actual ankle-origin stance estimator."""
    speed, slip = [], []
    for side in foot.transpose(1, 0, 2):
        for a, b in M.runs(side[:, 2] < np.quantile(side[:, 2], .05)+.005, 5):
            a, b = a+1, b-1
            if b-a >= 3:
                dx = float(np.linalg.norm(side[b-1, :2]-side[a, :2]))
                speed.append(dx/((b-1-a)*R.DT))
                slip.append(100*dx)
    return dict(stance_runs=len(speed), stance_speed_mean_m_s=float(np.mean(speed)) if speed else None,
                stance_speed_p90_m_s=float(np.percentile(speed, 90)) if speed else None,
                slip_per_stance_cm=float(np.mean(slip)) if slip else None)


def timing_report(rows, trace, timing, folder):
    loop, actor, prep = timing
    source = np.array([r["source_ms"] for r in trace["frames"]])
    n = len(source)
    if loop.shape != (n-1,) or actor.shape != (n,) or np.any(loop < actor[:-1]):
        raise ValueError("invalid paired time series")
    gen = source + (trace["preprocess_ms"]+prep)/n
    total = gen[:-1]+loop
    np.savez(folder / "timing.npz", generator_ms=gen, tracker_ms=actor, replay_tick_ms=loop, staged_total_ms=total)
    out = {k: M.distribution(s) for k, s in (("generator_ms", gen), ("tracker_ms", actor), ("loop_ms", total))}
    for k, dist in out.items():
        M.bound(rows, "V5", k+" mean per frame", dist["mean"], R.LIMITS[k])
    return out


def hard_ankle(sim):
    a = sim.get("ankle") or {}
    return (a.get("violating_substeps") == 0 and a.get("substeps", 0) > 0
            and a.get("initial_min_margin_rad", float("-inf")) >= 0)


def ankle_window(x, a, b):
    stats = {}
    for name, field in (("reference", "reference_ankle_margin"), ("raw_target", "target_ankle_margin"),
                        ("applied_target", "applied_target_ankle_margin"), ("measured", "ankle_margin"),
                        ("measured_substeps", "sub_ankle_margin")):
        if field not in x:
            stats[name] = None
            continue
        sl = ((x["sub_frame"] >= a) & (x["sub_frame"] < b) if name == "measured_substeps"
              else slice(a, min(b, len(x[field]) - 1) if name.endswith("target") else b))
        v = x[field][sl]
        stats[name] = dict(samples=len(v), min_margin_rad=float(v.min()) if v.size else None,
                           violations=int((v < 0).any(axis=1).sum()))
    return stats


def score_session(name, spans, trace, x, sim, timing, folder, baseline=None):
    validate_record(x, sim, len(trace["frames"]))
    report = score_motion(name, spans, trace, x, sim, folder, baseline)
    report["v5"] = timing_report(report["gates"], trace, timing, folder)
    return report


def record_metrics(x, folder):
    d, z = M.derived(x), feet(x)
    loads = np.c_[x["force_l"], x["force_r"]]
    np.savez(folder / "metrics.npz", **d, **z, normal_force_n=loads,
             sole_below_3cm=z["sole_min"] < .03, ref_sole_below_3cm=z["ref_sole_min"] < .03)
    return d, z, loads


def score_motion(name, spans, trace, x, sim, folder, baseline=None, *, live_switches=None, walk_requests=None):
    """Shared V1–V4 rules on a validated record and effective recipe windows."""
    fr, events = trace["frames"], trace["events"]
    d, z, loads = record_metrics(x, folder)
    error = d["joint_error"].max(1)
    rows, segments, switches = [], [], []
    M.gate(rows, "V1" if name == "speeds" else "V4", "measured ankle hard diamond",
           sim.get("ankle"), "initial + every substep within bounds", hard_ankle(sim))
    if name == "speeds":
        stats = M.v1(rows, sim, x, d, spans, np.array([f["command_target"] for f in fr]),
                     {s["label"]: skate(x["ref_foot"][s["lo"]:s["hi"]]) for s in spans})
    else:
        mode_events = live_switches
        if mode_events is None:
            mode_events = [e for e in events if e["event"] == "switch" and e["path"][0] is not None]
            expected = [(s["lo"], list(path)) for s, path in zip(spans[1:], R.SWITCH_PATHS)]
            actual = [(e["requested_f"], e["path"]) for e in mode_events]
            if actual != expected or any(e["effective_f"] != f for e, (f, _) in zip(mode_events, expected)):
                raise ValueError("required switch path not executed at its requested frame")
        M.gate(rows, "V4", "continuous no-fall replay", sim["success"], True, sim["success"])
    for span in spans:
        a, b, label = (span[k] for k in ("lo", "hi", "label"))
        fell = sim["fell_at"] is not None and sim["fell_at"] < b
        pose = M.pose(x, d, a, b, fell=fell)
        seg = dict(**span, sources=sorted({r["source"] for r in fr[a:b]}), pose=pose,
                   ankle=ankle_window(x, a, b),
                   robot_flight=flight(z["sole_min"], a, b), reference_flight=flight(z["ref_sole_min"], a, b))
        segments.append(seg)
        if name == "speeds":
            seg.update(velocity=stats[label])
            expected_mode = "stand" if label == "stop" else "walk"
            mode_ok = all(r["source"] == expected_mode for r in fr[a+50:b])
            M.gate(rows, "V1", label+" steady reference mode", seg["sources"], expected_mode, mode_ok)
            if expected_mode == "walk":
                seg["walk_diagnostic"] = optional_geometry(x, span, folder, pose, "walk")
            continue
        mode = span["mode"]
        if mode == "walk":
            mode_ok = seg["sources"] == ["walk"]
            M.gate(rows, "V2", label+" walk mode entry", seg["sources"], ["walk"], mode_ok)
            seg["velocity"] = M.v2_walk(rows, span, d, requested_f=None if walk_requests is None else walk_requests[label])
            seg["walk_diagnostic"] = optional_geometry(x, span, folder, pose, "walk")
        else:
            validate_playback(fr, span)
            if mode == "run":
                M.gate(rows, "V2", label+" full correct run reference/no fall", b-a, b-a, not fell)
                seg["velocity"] = M.velocity_summary(d, slice(a, b))
                speed = M.velocity_summary(d, slice(a+50, b))["robot_vel_mean"][0]
                for target, tol in ((2., .4), (1.3, .3), (1.9, .4)):
                    M.gate(rows, "V2", f"{label} historical cmd-speed band (not commanded)", speed,
                           [target-tol, target+tol], target-tol <= speed <= target+tol, hard=False)
                seg["run_diagnostic"] = optional_geometry(x, span, folder, pose, "run")
            else:
                M.gate(rows, "V3", label+" full Charleston playback", b-a, R.DANCE_FRAMES, True)
                a_gates = optional_geometry(x, span, folder, pose, "charleston")
                seg["charleston_a_gates"] = a_gates
                M.v3(rows, label, pose, baseline, a_gates)
        if len(segments) > 1:
            e = mode_events[len(switches)]
            metrics = M.switch_metrics(error, x["tilt"], a, b,
                                       requested_f=None if live_switches is None else e["requested_f"])
            # These are join keys and boundary snapshots for the original per-frame trace.
            switches.append(dict(**e, **metrics,
                                 ankle=ankle_window(x, a, min(a+50, b)),
                                 detail_frames=[a-1, min(a+60, b)],
                                 compiler_before=fr[a-1], compiler_after=fr[a],
                                 feet_before_after=dict(sole_min_m=z["sole_min"][a-1:a+1].tolist(),
                                                        ref_sole_min_m=z["ref_sole_min"][a-1:a+1].tolist(),
                                                        normal_force_n=loads[a-1:a+1].tolist())))
    if name != "speeds":
        M.v4(rows, switches)
    return dict(gates=rows, segments=segments, switches=switches, sim=sim, baseline=baseline)


def environment(generator, tracker):
    import mujoco
    import onnxruntime
    opts = tracker.get_session_options()
    return dict(platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                cpu_count=os.cpu_count(), python=sys.version, numpy=np.__version__, mujoco=mujoco.__version__,
                onnxruntime=onnxruntime.__version__, generator_providers=generator.sess.get_providers(),
                tracker_providers=tracker.get_providers(), tracker_intra_threads=opts.intra_op_num_threads,
                tracker_inter_threads=opts.inter_op_num_threads, generator_threads="ORT defaults",
                thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                control_hz=R.FPS, physics_decimation=S.SUBSTEPS, blend_s=R.BLEND_S)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--generator", type=Path, help="CPU LocoGen ONNX, with adjacent JSON")
    p.add_argument("--onnx", type=Path, help="D2 external-goal tracker ONNX")
    p.add_argument("--plans-only", action="store_true")
    args = p.parse_args(argv)
    if not args.plans_only and not (args.generator and args.onnx):
        p.error("--generator and --onnx are required except with --plans-only")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    result = {"scope": "simulation measurements only", "pass": False, "sessions": {}}
    try:
        paths, plans = recipes()
        for name, (timeline, spans) in plans.items():
            folder = root / name
            folder.mkdir()
            write(folder / "timeline.json", timeline)
            write(folder / "spans.json", spans)
        if args.plans_only:
            result.update(status="plans_only")
            return 0
        generator = C.lg.LocoGenRuntime(str(args.generator))
        tracker = P.session(args.onnx)
        result.update(environment=environment(generator, tracker), sha256={
            k: S.sha256(v) for k, v in dict(**paths, generator=args.generator, tracker=args.onnx,
                                           generator_metadata=args.generator.with_suffix(".json"), xml=S.XML).items()})
        for name, (timeline, spans) in plans.items():
            folder = root / name
            try:
                reference, trace = compile_session(generator, timeline, folder)
                x, sim, times = replay(reference, tracker, folder, timed=True)
                baseline = None
                if name != "speeds":
                    try:
                        _, baseline, _ = replay(paths[name], tracker, folder / "from_reset")
                    except Exception as exc:
                        baseline = dict(error=repr(exc), success=False)
                report = score_session(name, spans, trace, x, sim, times, folder, baseline)
                write(folder / "score.json", report)
                result["sessions"][name] = dict(score=f"{name}/score.json", gates=report["gates"])
            except Exception as exc:
                result["sessions"][name] = dict(error=repr(exc), gates=[])
        groups = {"speeds": ("V1", "V5"), "ref6": ("V2", "V3", "V4", "V5"), "m16": ("V2", "V3", "V4", "V5")}
        result["gates"] = {}
        for gid in ("V1", "V2", "V3", "V4", "V5"):
            case_checks = []
            for name, required in groups.items():
                if gid in required:
                    s = result["sessions"].get(name, {})
                    rows = [r for r in s.get("gates", []) if r["gate"] == gid and r["hard"]]
                    case_checks.append(bool(rows) and "error" not in s and all(r["passed"] for r in rows))
            result["gates"][gid] = all(case_checks)
        result["pass"] = all(result["gates"].values())
        return int(not result["pass"])
    except Exception as exc:
        result.update(error=repr(exc))
        return 1
    finally:
        write(root / "summary.json", result)
        print(f"{root / 'summary.json'}: {result.get('gates', result.get('error', result.get('status')))}")


if __name__ == "__main__":
    raise SystemExit(main())
