#!/usr/bin/env python3
"""Diagnostic live D2 CPU replay (no compiled reference, no V acceptance claim).

Example: python tools/f1_unified_live_sim.py --session ref6 --generator loco.onnx
    --onnx tracker.onnx --out NEW_DIR

Frozen recipes are arrival schedules, NOT reference schedules. The custom
--timeline option also takes offline JSON syntax (f/t stamps), with assets
registered separately via --clip. Both run K+1 extra ticks after the requested
schedule so its final delayed samples can be observed. This is an as-fast-as-
possible synchronous CPU simulation, not a wall-clock-paced robot interface.

Use replay_live(..., event_source=callback) for inputs not known ahead of time.
The callback is polled only inside the physical replay's actual control loop.
InputRejected is logged and the same tick is spent without that input; no
implicit retry, queuing or delay. Unexpected exceptions stop the rollout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import f1_unified_command as C
import f1_unified_command_recipe as R
import f1_unified_command_sim as Sim
import f1_unified_live as Live
import f1_unified_run as Run

S, P = Run.S, Run.P


def timeline_source(timeline):
    """Diagnostic arrival adapter only; neither invokes nor supplies a compiler."""
    n, schedule = C._schedule(timeline)

    def poll(f):
        ev = schedule.get(f)
        return None if ev is None else {k: v for k, v in ev.items() if k not in ("f", "t")}

    return n, poll


def _snapshot(event):
    # LiveReference accepts Paths and numpy commands as well as JSON values.
    def convert(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, (np.ndarray, np.generic)):
            return v.tolist()
        raise TypeError(type(v).__name__)

    try:
        return json.loads(json.dumps(event, default=convert, allow_nan=False))
    except (ValueError, TypeError, OverflowError):
        return {"unserializable_input": repr(event)}


class TickSource:
    """Record arrivals, frontier receipts and *visible* effects separately."""
    def __init__(self, reference, event_source):
        if reference.K != S.K or reference.next_tick != 0:
            raise ValueError("expected fresh D2 LiveReference")
        self.reference, self.event_source = reference, event_source
        self.frames, self.events, self.arrivals = [], [], []
        self.poll_ms, self.reference_ms = [], []

    def __call__(self, f):
        start = perf_counter_ns()
        event = self.event_source(f)
        self.poll_ms.append((perf_counter_ns() - start) / 1e6)
        arrival = None
        if event is not None:
            arrival = dict(requested_f=f, input=_snapshot(event), status="attempted")
            self.arrivals.append(arrival)
        start = perf_counter_ns()
        try:
            tick = self.reference.tick(f, event)
        except Live.InputRejected as exc:
            if arrival is None:
                raise
            arrival.update(status="rejected", error=str(exc))
            tick = self.reference.tick(f)
        self.reference_ms.append((perf_counter_ns() - start) / 1e6)
        if arrival is not None and arrival["status"] != "rejected":
            receipt = tick.scheduled
            if receipt is None:
                raise RuntimeError("accepted live input missing scheduling receipt")
            arrival.update(status="accepted", scheduled_f=receipt.scheduled_f,
                           latency_frames=receipt.latency_frames, latency_s=receipt.latency_s)
        self.frames.append(tick.info)
        self.events.extend(tick.events)
        return tick

    def trace(self):
        return dict(dt=S.DT, K=S.K, frames=self.frames, events=self.events, arrivals=self.arrivals,
                    committed_through=self.reference.committed_through,
                    next_tick=self.reference.next_tick,
                    # Committed tail poses after the final visible sample are NOT a scored record.
                    buffered_frames=self.reference.buffered_frames)


def effective_spans(requested, trace):
    """Map frozen labeled windows to observed label effects (never guess missing effects).

    This is a scorer handoff, not an adaptation of score_session. In arbitrary
    schedules label effects need not equal command application; consumers must
    consult command_to_generator and switch events, as well as per-frame source.
    """
    labels = {e["label"]: e for e in trace["events"] if e["event"] == "label"}
    result = []
    for span in requested:
        event = labels.get(span["label"])
        if event is None or event["requested_f"] != span["lo"]:
            raise ValueError(f"missing effective label: {span['label']}")
        a = event["effective_f"]
        b = a + span["hi"] - span["lo"]
        if b > len(trace["frames"]) or (result and a != result[-1]["hi"]):
            raise ValueError(f"incomplete/noncontiguous effective window: {span['label']}")
        result.append(dict(span, lo=a, hi=b))
    return result


def replay_live(runtime, sess, folder, *, frames, event_source, clips=(), clip_dir=".", requested_spans=None):
    """Run one independent D2 plant, fresh live scheduler and one external-goal actor.

    frames is the number of evaluated control ticks (last action not applied).
    No implicit tail extension here; the diagnostic CLI chooses its own length.
    Outputs survive partial failures; sim.json describes completeness/errors.
    The callback gets only the current integer tick, and returns an optional
    event. No warmup invokes it, and no future callback is prefetched.
    """
    C._integer(frames, "frames", 2)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    sim, rows, subs = Sim.FrameClock(), [], []
    sim.update(success=False, frames_total=frames, attempted_frame=None, stage="setup",
               mode="live_d2_cpu_diagnostic", reference_precompiled=False, K=S.K,
               end_s=(frames - 1) * S.DT, project_ankle_target=False)
    source = None
    prep_ms = None
    end = None
    try:
        start = perf_counter_ns()
        reference = Live.LiveReference(runtime, clips=clips, clip_dir=clip_dir, K=S.K, blend_s=R.BLEND_S)
        prep_ms = (perf_counter_ns() - start) / 1e6
        source = TickSource(reference, event_source)
        query = P.onnx_policy(sess)

        def policy(o, g):
            start = perf_counter_ns()
            a = query(o, g)
            sim.actor.append((perf_counter_ns() - start) / 1e6)
            return a

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            Run.replay(None, policy, rows, subs, sim, history_length=P.history_length(sess),
                       frame_source=source, frames_total=frames)
        end = perf_counter_ns()
        sim["stage"] = "done"
    except Exception as exc:
        sim["error"] = dict(type=type(exc).__name__, message=str(exc), stage=sim["stage"],
                            frame=sim["attempted_frame"])
    try:
        path = folder / "rollout.npz"
        Run.outputs(path, rows, subs, sim)
        if sim["complete"]:
            with np.load(path, allow_pickle=False) as x:
                Sim.validate_record(dict(x), sim, frames)
    except Exception as exc:
        sim.update(complete=False, output_error=repr(exc))

    trace = source.trace() if source is not None else dict(dt=S.DT, K=S.K, frames=[], events=[], arrivals=[])
    Sim.write(folder / "live_trace.json", trace)
    sim["rejected_inputs"] = sum(e["status"] == "rejected" for e in trace["arrivals"])
    sim["success"] = (sim["complete"] and sim["fell_at"] is None and not sim["rejected_inputs"]
                      and "error" not in sim and "output_error" not in sim)
    # Frame markers bracket the actual integrated loop, including poll,
    # reference generation, inference, recording and all four physics steps.
    # No adding generator time a second time or amortizing startup into it.
    loops = np.diff(sim.start) / 1e6
    poll = np.array(source.poll_ms if source else [])
    ref = np.array(source.reference_ms if source else [])
    actor = np.array(sim.actor)
    terminal = None if end is None else (end - sim.start[-1]) / 1e6
    np.savez(folder / "timing.npz", frame_start_ms=(np.array(sim.start, dtype=np.int64)-sim.start[0])/1e6
             if sim.start else np.empty(0), event_poll_ms=poll, reference_tick_ms=ref,
             tracker_ms=actor, integrated_tick_ms=loops,
             terminal_eval_ms=np.array([] if terminal is None else [terminal]),
             startup_reference_ms=np.array([] if prep_ms is None else [prep_ms]))
    sim["timing"] = {k: Sim.M.distribution(v) if len(v) else None for k, v in
                     (("event_poll_ms", poll), ("reference_tick_ms", ref), ("tracker_ms", actor),
                      ("integrated_tick_ms", loops))}
    sim["timing"].update(startup_reference_ms=prep_ms, terminal_eval_ms=terminal,
                         integrated_ticks_over_20ms=int((loops > 20).sum()))
    Sim.write(folder / "sim.json", sim)

    handoff = dict(status="unscored", scope="live diagnostic only; no V1-V5 pass/fail",
                   rollout="rollout.npz" if rows else None, simulation="sim.json", timing="timing.npz",
                   trace="live_trace.json", complete=sim["complete"],
                   notes=["Use observed effective_f, not requested_f, for reference windows; preserve both for latency.",
                          "Startup stand prefix is outside the labeled recipe windows but inside continuous replay.",
                          "Check command_to_generator, switch, superseded and rejected inputs; labels alone are insufficient.",
                          "Existing offline score_session assumes zero-latency switches and staged timing; adapt before use.",
                          "V3 still needs a separately evaluated from-reset baseline; none is supplied here."])
    if requested_spans is not None:
        Sim.write(folder / "requested_spans.json", requested_spans)
        handoff["requested_spans"] = "requested_spans.json"
        try:
            spans = effective_spans(requested_spans, trace)
            Sim.write(folder / "effective_spans.json", spans)
            handoff["effective_spans"] = "effective_spans.json"
        except ValueError as exc:
            handoff["span_error"] = str(exc)
    Sim.write(folder / "scorer_handoff.json", handoff)
    return sim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--generator", required=True, type=Path, help="CPU LocoGen ONNX with adjacent JSON")
    p.add_argument("--onnx", required=True, type=Path, help="D2 external-goal tracker ONNX")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--session", choices=("speeds", "ref6", "m16", "all"))
    mode.add_argument("--timeline", type=Path, help="custom offline timeline used only for event arrivals")
    p.add_argument("--clip", type=Path, action="append", default=[], help="prepared asset for custom timeline, exact play path")
    args = p.parse_args(argv)
    if args.clip and not args.timeline:
        p.error("--clip is for custom timelines")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    result = dict(scope="live D2 CPU diagnostic, unscored", sessions={})
    try:
        tracker = P.session(args.onnx)
        if args.timeline:
            paths = {str(i): path for i, path in enumerate(args.clip)}
            plans = {"custom": (json.loads(args.timeline.read_text()), None)}
        else:
            paths, plans = Sim.recipes()
            if args.session and args.session != "all":
                plans = {args.session: plans[args.session]}
        result["sha256"] = {k: S.sha256(v) for k, v in dict(**paths, generator=args.generator,
                             generator_metadata=args.generator.with_suffix(".json"), tracker=args.onnx, xml=S.XML).items()}
        if args.timeline:
            result["sha256"]["timeline"] = S.sha256(args.timeline)
        for name, (timeline, spans) in plans.items():
            try:
                n, poll = timeline_source(timeline)
                runtime = C.lg.LocoGenRuntime(str(args.generator))
                result["environment"] = Sim.environment(runtime, tracker)
                clips = list(paths.values()) if args.timeline else ([] if name == "speeds" else [paths["run"], paths[name]])
                sim = replay_live(runtime, tracker, root / name, frames=n+S.K+1, event_source=poll,
                                  clips=clips, requested_spans=spans)
                Sim.write(root / name / "arrival_timeline.json", timeline)
                result["sessions"][name] = dict(sim=f"{name}/sim.json", handoff=f"{name}/scorer_handoff.json",
                                                complete=sim["complete"], error=sim.get("error") or sim.get("output_error"),
                                                rejected_inputs=sim["rejected_inputs"], fell_at=sim["fell_at"])
            except Exception as exc:
                result["sessions"][name] = dict(complete=False, error=repr(exc))
        # Falls are measurements, not execution failures (as in fixed replay).
        return int(any(not s["complete"] or s.get("error") or s.get("rejected_inputs") for s in result["sessions"].values()))
    except Exception as exc:
        result["error"] = repr(exc)
        return 1
    finally:
        Sim.write(root / "summary.json", result)
        print(root / "summary.json")


if __name__ == "__main__":
    raise SystemExit(main())
