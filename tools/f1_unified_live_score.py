#!/usr/bin/env python3
"""Score artifacts from f1_unified_live_sim.py without rerunning a plant or actor.

python tools/f1_unified_live_score.py --live LIVE_ROOT --out NEW_DIR
    [--session speeds|ref6|m16|custom] [--baseline OFFLINE_SUITE_ROOT]

Unlabeled/custom runs are diagnostic only. V3 needs a separate from-reset
baseline from the offline suite, with matching tracker, XML and dance hashes.
Reports refer to the original, unmodified full rollout, trace and timing files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import f1_unified_command_recipe as R
import f1_unified_command_score as M
import f1_unified_command_sim as Sim


GROUPS = {"speeds": ("V1", "V5"), "ref6": ("V2", "V3", "V4", "V5"),
          "m16": ("V2", "V3", "V4", "V5")}
TIMING_COUNTS = dict(frame_start_ms=0, event_poll_ms=0, reference_tick_ms=0, tracker_ms=0,
                     integrated_tick_ms=-1, startup_reference_ms=None, terminal_eval_ms=None)


def read(path):
    return json.loads(path.read_text())


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def timing_report(rows, timing, n):
    out = {}
    for key, offset in TIMING_COUNTS.items():
        count = 1 if offset is None else n+offset
        if timing[key].shape != (count,):
            raise ValueError(f"wrong timing sample count: {key}")
        out[key] = M.distribution(timing[key])
    start, loop = timing["frame_start_ms"], timing["integrated_tick_ms"]
    parts = timing["event_poll_ms"] + timing["reference_tick_ms"] + timing["tracker_ms"]
    if (start[0] != 0 or not np.allclose(np.diff(start), loop, rtol=0, atol=1e-8)
            or np.any(loop+1e-8 < parts[:-1]) or timing["terminal_eval_ms"][0]+1e-8 < parts[-1]):
        raise ValueError("inconsistent integrated timing series")
    out["integrated_ticks_over_20ms"] = int((loop > 1000*R.DT).sum())
    # Reference tick includes generation; integrated time includes that tick
    # already. Startup and the terminal no-physics evaluation are separate.
    for gate, measured in (("generator_ms", "reference_tick_ms"), ("tracker_ms", "tracker_ms"),
                           ("loop_ms", "integrated_tick_ms")):
        M.bound(rows, "V5", gate+" mean per frame", out[measured]["mean"], R.LIMITS[gate])
    return out


def validate_trace(trace, sim, n):
    fr = trace["frames"]
    if (trace["dt"] != R.DT or trace["K"] != Sim.S.K or sim["K"] != trace["K"]
            or trace["next_tick"] != n or trace["committed_through"] != n+trace["K"]
            or [f["f"] for f in fr] != list(range(n))
            or any(f["source"] not in ("stand", "walk", "run", "charleston") for f in fr)):
        raise ValueError("misaligned live trace")
    arrivals = trace["arrivals"]
    if ([e["requested_f"] for e in arrivals] != sorted({e["requested_f"] for e in arrivals})
            or any(type(e["requested_f"]) is not int or not 0 <= e["requested_f"] < n for e in arrivals)
            or sum(e["status"] == "rejected" for e in arrivals) != sim["rejected_inputs"]):
        raise ValueError("invalid live arrivals")
    for e in arrivals:
        if e["status"] == "rejected":
            continue
        if e["status"] != "accepted" or e["scheduled_f"]-e["requested_f"] != trace["K"]+1:
            raise ValueError("invalid live scheduling receipt")
        check_latency(e, e["scheduled_f"])
    last = -1
    for e in trace["events"]:
        f = e["effective_f"]
        if type(f) is not int or type(e["requested_f"]) is not int or not 0 <= e["requested_f"] <= f < n or f < last:
            raise ValueError("invalid effective event tick")
        check_latency(e, f)
        last = f


def check_latency(e, tick):
    delay = tick-e["requested_f"]
    if e["latency_frames"] != delay or not np.isclose(e["latency_s"], delay*R.DT, rtol=0, atol=1e-12):
        raise ValueError("inconsistent live event latency")


def frozen_plan(name, requested):
    if name == "speeds":
        return R.speed_plan()
    # Paths in runner traces are absolute on the producer, not the scorer.
    # Use the local pinned run asset for its length, not the reported span.
    run_path = R.REPO / R.ASSETS["run"][0]
    if Sim.S.sha256(run_path) != R.ASSETS["run"][1]:
        raise ValueError("local frozen run reference digest mismatch")
    return R.switch_plan(requested[1]["clip"], requested[3]["clip"], len(arrays(run_path)["joint_pos"]))


def recipe_effects(name, requested, timeline, trace):
    expected_timeline, expected_spans = frozen_plan(name, requested)
    if requested != expected_spans or (timeline is not None and timeline != expected_timeline):
        raise ValueError("not the frozen arrival recipe")
    fr, events, arrivals = (trace[k] for k in ("frames", "events", "arrivals"))
    expected = [(e["f"], {k: v for k, v in e.items() if k != "f"}) for e in expected_timeline["events"]]
    if any(e["status"] != "accepted" for e in arrivals) or [(e["requested_f"], e["input"]) for e in arrivals] != expected:
        raise ValueError("frozen arrivals missing, rejected, or changed")
    receipt = {e["requested_f"]: e["scheduled_f"] for e in arrivals}
    if any(e["event"] == "command_superseded" for e in events):
        raise ValueError("frozen command was superseded")
    apps = [e for e in events if e["event"] == "command_to_generator"]
    if [(e["requested_f"], e["target"]) for e in apps] != [(f, e["cmd"]) for f, e in expected if "cmd" in e]:
        raise ValueError("frozen command applications missing or changed")
    for e in apps:
        f = e["effective_f"]
        if (f != receipt[e["requested_f"]] or fr[f]["source"] != e["source"]
                or e["source"] not in ("walk", "stand")):
            raise ValueError("frozen command did not reach the generator on its effective tick")
    targets, target = {e["effective_f"]: e["target"] for e in apps}, [0, 0, 0]
    for i, row in enumerate(fr):
        target = targets.get(i, target)
        if row["command_target"] != target:
            raise ValueError(f"wrong live command target at tick {i}")
    labels = [e for e in events if e["event"] == "label"]
    if ([(e["requested_f"], e["label"]) for e in labels] != [(s["lo"], s["label"]) for s in requested]
            or any(e["effective_f"] != receipt[e["requested_f"]] for e in labels)):
        raise ValueError("missing or misaligned effective recipe label")
    # Boundaries come from observed effects, not from shifting the rollout.
    # The final authored duration excludes any extra terminal/tail samples.
    starts = [e["effective_f"] for e in labels]
    ends = starts[1:] + [starts[-1]+requested[-1]["hi"]-requested[-1]["lo"]]
    spans = []
    for s, e, a, b in zip(requested, labels, starts, ends):
        if not 0 <= a < b <= len(fr) or b-a != s["hi"]-s["lo"]:
            raise ValueError(f"incomplete effective window: {s['label']}")
        spans.append(dict(s, lo=a, hi=b, requested_f=e["requested_f"], effective_f=a,
                          latency_frames=e["latency_frames"], latency_s=e["latency_s"]))
    if any(r["source"] != "stand" for r in fr[:starts[0]]):
        raise ValueError("unexpected source in startup prefix")
    switches = [e for e in events if e["event"] == "switch"]
    changes = [(f, [prev, row["source"]]) for f, (prev, row) in
               enumerate(zip([None] + [r["source"] for r in fr[:-1]], fr)) if prev != row["source"]]
    if [(e["effective_f"], e["path"]) for e in switches] != changes:
        raise ValueError("switch paths disagree with observed frame sources")
    walk_requests = {}
    mode_switches = []
    if name != "speeds":
        mode_switches = [e for e in switches if starts[0] < e["effective_f"] < ends[-1]]
        actual = [(e["requested_f"], e["effective_f"], tuple(e["path"])) for e in mode_switches]
        wanted = [(s["requested_f"], s["lo"], p) for s, p in zip(spans[1:], R.SWITCH_PATHS)]
        lead = [e for e in switches if e["effective_f"] == starts[0]]
        if actual != wanted or [(e["requested_f"], e["path"]) for e in lead] != [(0, ["stand", "walk"])]:
            raise ValueError("required live switch path missing or misaligned")
        walk_requests = {s["label"]: s["requested_f"] for s in spans if s["mode"] == "walk"}
    return spans, mode_switches, walk_requests


def score_directory(name, source, folder, baseline=None):
    """Score a session directory and persist a report even if scoring is blocked."""
    source, folder = Path(source).resolve(), Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(session=name, status="unscored", gates=[],
                  inputs={k: str(source / k) for k in ("sim.json", "rollout.npz", "live_trace.json", "timing.npz",
                                                       "requested_spans.json", "arrival_timeline.json") if (source / k).is_file()})
    try:
        sim = report["sim"] = read(source / "sim.json")
        trace = read(source / "live_trace.json")
        report.update(events=trace["events"], arrivals=trace["arrivals"])
        if (sim["mode"] != "live_d2_cpu_diagnostic" or sim["reference_precompiled"] is not False
                or sim["project_ankle_target"] is not False or sim.get("error") or sim.get("output_error")):
            raise ValueError("not an error-free, unprojected live CPU record")
        n = sim["frames_total"]
        x = arrays(source / "rollout.npz")
        Sim.validate_record(x, sim, n)
        validate_trace(trace, sim, n)
        if sim["success"] != (sim["fell_at"] is None and sim["rejected_inputs"] == 0):
            raise ValueError("inconsistent live success flag")
        timing_rows = []
        report["v5"] = timing_report(timing_rows, arrays(source / "timing.npz"), n)
        report["coverage"] = dict(full=[0, n], labeled=None, startup=None, tail=None)
        report["full_ankle"] = Sim.ankle_window(x, 0, n)
        if name in GROUPS:
            timeline_path = source / "arrival_timeline.json"
            timeline = read(timeline_path) if timeline_path.is_file() else None
            spans, switches, walk_requests = recipe_effects(name, read(source / "requested_spans.json"), timeline, trace)
            lo, hi = spans[0]["lo"], spans[-1]["hi"]
            report["coverage"].update(labeled=[lo, hi], startup=[0, lo], tail=[hi, n])
            report.update(Sim.score_motion(name, spans, trace, x, sim, folder, baseline,
                                           live_switches=switches, walk_requests=walk_requests))
            report["gates"].extend(timing_rows)
            report["status"] = "scored"
        else:
            Sim.record_metrics(x, folder)
            report["status"] = "diagnostic_only"
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        report.update(status="unscored", error=str(exc))
    Sim.write(folder / "score.json", report)
    return report


def load_baseline(name, root, live_summary):
    offline = read(root / "summary.json")["sha256"]
    live = live_summary["sha256"]
    if any(not live.get(k) or live[k] != offline.get(k) for k in ("tracker", "xml", name)):
        raise ValueError("from-reset baseline tracker/XML/dance digest mismatch")
    path = root / name / "from_reset" / "sim.json"
    return dict(read(path), source=str(path.resolve()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", required=True, type=Path, help="live runner output root")
    p.add_argument("--out", required=True, type=Path, help="new score output directory")
    p.add_argument("--session", choices=(*GROUPS, "custom"))
    p.add_argument("--baseline", type=Path, help="offline suite root containing from-reset reports")
    args = p.parse_args(argv)
    live = read(args.live / "summary.json")
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(scope="live CPU simulation measurements only", sessions={}, environment=live.get("environment"),
                  sha256=live.get("sha256"))
    names = [args.session] if args.session else [k for k in (*GROUPS, "custom") if k in live["sessions"]]
    for name in names:
        baseline = None
        if args.baseline and name in ("ref6", "m16"):
            try:
                baseline = load_baseline(name, args.baseline, live)
            except (OSError, KeyError, ValueError) as exc:
                baseline = dict(error=str(exc), success=False)
        report = score_directory(name, args.live / name, args.out / name, baseline)
        session = dict(score=f"{name}/score.json", status=report["status"], gates={})
        for group in GROUPS.get(name, ()):
            rows = [r for r in report["gates"] if r["gate"] == group and r["hard"]]
            session["gates"][group] = report["status"] == "scored" and bool(rows) and all(r["passed"] for r in rows)
        result["sessions"][name] = session
    result["gates"] = {g: all(result["sessions"].get(k, {}).get("gates", {}).get(g, False)
                             for k in GROUPS if g in GROUPS[k]) for g in ("V1", "V2", "V3", "V4", "V5")}
    result["pass"] = all(result["gates"].values())
    Sim.write(args.out / "summary.json", result)
    print(args.out / "summary.json")
    return int(not names or any(s["status"] == "unscored" or not all(s["gates"].values())
                                for s in result["sessions"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
