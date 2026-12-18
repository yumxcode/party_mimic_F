#!/usr/bin/env python3
"""Audit a saved, unprojected F1 fixed-suite rollout (NumPy only; no replay).

Example (run from repository root; repeat with --mode walk or ref6):
  python tools/f1_unified_phase_audit.py --mode run --trace eval12/seen_run_4/trace.npz \
    --sim eval12/seen_run_4/sim.json --reference /exact/fixed/reference.npz \
    --gates eval12/seen_run_4/gates.json --out /scratch/run4-phase.json

Reference event/phase windows are applied to BOTH streams on the original clock.
Native stance/swing summaries are separate. No resampling, shifting, substitution,
or gate changes. A successful command means the audit was written, not a pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import f1_unified_stack as S
from f1_unified_run import SIDES, TENDONS

# Same local corners as D2 check_motion_f1 and the gait scorer.
CORNERS = np.array([[[-.0967, y0, -.0337], [.1071, y0, -.0337],
                     [-.0967, y1, -.0337], [.1071, y1, -.0337]]
                    for y0, y1 in ((-.0395, .0365), (-.0365, .0395))])
RADIUS, CONTACT_H, LOAD_N = .002, .03, 5.
STANCE_PHASES = ("heel_strike", "loaded_midstance", "roll_off_push_off")
REF6_SHA = "55e01e0b133c2931d2bd55b211b80d85145d826b6dda83ea6ec64d7868b94ca7"


def spans(mask, minimum=1):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= minimum]


def pct(mask):
    return float(100 * np.mean(mask)) if len(mask) else None


def percentiles(values):
    return {f"p{p}": float(np.percentile(values, p)) if len(values) else None
            for p in (50, 90, 95)}


def checked_inputs(trace, reference, sim, mode):
    """Validate fixed-runner provenance, native clock, samples and substep indexing."""
    sha = S.sha256(reference)
    if sha != sim.get("sha256", {}).get("reference") or (mode == "ref6" and sha != REF6_SHA):
        raise ValueError("reference SHA256 does not match the original replay/reference identity")
    if sim.get("sha256", {}).get("xml") != S.XML_SHA:
        raise ValueError("expected the D2 fixed-replay model hash")
    # Historical raw-suite reports predate the projection option entirely.
    if (sim.get("project_ankle_target", False) is not False or sim.get("complete") is not True
            or "error" in sim or "output_error" in sim):
        raise ValueError("expected a complete raw fixed replay (not a projected-target arm)")
    d, info = S.load_reference(reference)
    n = info["source_frames"]
    if info["source_fps"] != 50 or n < 3 or (mode == "ref6" and n != 1016):
        raise ValueError("expected native 50 Hz reference, including both endpoints")
    if any(sim.get(k) != n for k in ("frames_total", "frames_played", "source_frames")) or sim.get("source_fps") != 50:
        raise ValueError("sim report and reference length/rate do not agree")

    def array(x, key, shape):
        a = x[key]
        if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"invalid {key}: expected finite numeric {shape}")
        return a

    steps = (n - 1) * S.SUBSTEPS
    shapes = dict(fps=(), frames_total=(), frames=(n,), time=(n,),
                  q=(n, S.J), ref_q=(n, S.J), target_q=(n, S.J), applied_target_q=(n, S.J),
                  root_pos=(n, 3), ref_root_pos=(n, 3), ref_root_quat=(n, 4),
                  foot=(n, 2, 3), ref_foot=(n, 2, 3), foot_R=(n, 2, 3, 3), ref_foot_R=(n, 2, 3, 3),
                  force_l=(n,), force_r=(n,), ankle_margin=(n, 4), reference_ankle_margin=(n, 4),
                  target_ankle_margin=(n, 4), sub_time=(steps,), sub_frame=(steps,),
                  sub_step=(steps,), sub_ankle_value=(steps, 4), sub_ankle_margin=(steps, 4))
    with np.load(trace, allow_pickle=False) as x:
        t = {key: array(x, "target_q" if key == "applied_target_q" and key not in x
                       and "project_ankle_target" not in sim else key, shape)
             for key, shape in shapes.items()}
        if tuple(x["tendon_names"].astype(str)) != TENDONS or tuple(x["joint_names"].astype(str)) != S.tables()[0]:
            raise ValueError("unexpected joint/tendon order")
    for key, expected in (("fps", 50), ("frames_total", n), ("frames", np.arange(n)),
                          ("sub_frame", np.repeat(np.arange(1, n), S.SUBSTEPS)),
                          ("sub_step", np.tile(np.arange(1, S.SUBSTEPS + 1), n - 1)),
                          ("ref_q", d["q"]), ("ref_root_pos", d["root_p"]),
                          ("ref_root_quat", d["root_quat"]), ("applied_target_q", t["target_q"])):
        if not np.array_equal(t[key], expected):
            raise ValueError(f"{key} does not agree with the exact fixed replay contract")
    for key, ticks in (("time", np.arange(n) * S.DT),
                       ("sub_time", np.arange(1, steps + 1) * (S.DT / S.SUBSTEPS))):
        if not np.allclose(t[key], ticks, rtol=0, atol=1e-8):
            raise ValueError(f"invalid {key} clock")
    ankle = sim.get("ankle", {})
    if (ankle.get("substeps") != steps
            or ankle.get("violating_substeps") != int((t["sub_ankle_margin"] < 0).any(axis=1).sum())
            or ankle.get("min_margin_rad") != float(t["sub_ankle_margin"].min())
            or ankle.get("initial_min_margin_rad") != float(t["ankle_margin"][0].min())):
        raise ValueError("trace substep margins do not agree with sim report")
    return t, sha


def stream(t, reference=False):
    p = "ref_" if reference else ""
    corners = t[p + "foot"][:, :, None] + np.einsum("nsij,skj->nski", t[p + "foot_R"], CORNERS)
    z = corners[..., 2]
    center = corners.mean(axis=2)
    height = z.min(axis=-1) - RADIUS
    pitch = np.degrees(np.arctan2(z[..., [0, 2]].mean(-1) - z[..., [1, 3]].mean(-1), .2038))
    roll = np.degrees(np.arctan2(z[..., [2, 3]].mean(-1) - z[..., [0, 1]].mean(-1), .076))
    # Different legacy definitions: W6/R6/R9 use sphere bottoms; W7/A4 uses center height.
    root = t[p + "root_pos"].astype(float)
    return dict(height=height, center=center, pitch=pitch, roll=roll, contact=height < CONTACT_H,
                flat_contact=z.min(axis=-1) < CONTACT_H, root=root,
                root_v=np.gradient(root, S.DT, axis=0), foot_v=np.gradient(center, S.DT, axis=0),
                load=None if reference else np.column_stack((t["force_l"], t["force_r"])))


def stance_parts(a, b):
    n = b - a
    return a + max(2, round(.15 * n)), b - max(2, round(.25 * n))


def stance_segments(a, b):
    lo, hi = stance_parts(a, b)
    return zip(STANCE_PHASES, (a, lo, hi), (lo, hi, b))


def flat_mask(d, s, mode):
    c = d["flat_contact"][:, s]
    stance, loaded = np.zeros_like(c), np.zeros_like(c)
    for a, b in spans(c, 8):
        stance[a:b] = True
        lo, hi = stance_parts(a, b)
        loaded[lo:hi] = True
    # Match the unchanged D2 geometry script's fallback; disclose actual denominator.
    use, phase = (stance, "stance") if stance.sum() >= 10 else (c, "contact_fallback")
    if mode != "ref6" and loaded.sum() >= 10:
        use, phase = loaded, "loaded"
    p, r = (10, 8) if mode == "ref6" else (15, 10)
    flat = (np.abs(d["pitch"][:, s]) <= p) & (np.abs(d["roll"][:, s]) <= r)
    return use, flat, phase


def flat_counts(use, flat):
    misses = np.flatnonzero(use & ~flat)
    return dict(scored_frames=int(use.sum()), nonflat_frames=len(misses),
                flat_pct=pct(flat[use]), nonflat_frame_indices=misses.tolist())


def drift(d, s, a, b):
    """Samples a through b inclusive; net and accumulated horizontal travel."""
    xy = d["center"][a:b + 1, s, :2]
    delta = xy[-1] - xy[0]
    return dict(net_cm=float(100 * np.linalg.norm(delta)), net_xy_cm=(100 * delta).tolist(),
                path_cm=float(100 * np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))


def window(d, s, a, b):
    if b <= a:
        return None
    h, v = d["height"][a:b, s], d["root_v"][a:b]
    apex = int(np.argmax(h))
    load = d["load"]
    # Use only observed intervals between samples; no synthetic interval after last sample.
    area = lambda f: float(S.DT * ((f[:-1] + f[1:]) / 2).sum()) if len(f) > 1 else None
    return dict(sole_height_min_m=float(h.min()), sole_apex_m=float(h[apex]), apex_frame=a + apex,
                apex_phase_fraction=apex / (len(h) - 1) if len(h) > 1 else None,
                sole_pitch_start_deg=float(d["pitch"][a, s]), sole_pitch_end_deg=float(d["pitch"][b-1, s]),
                sole_pitch_abs_p95_deg=float(np.percentile(np.abs(d["pitch"][a:b, s]), 95)),
                sole_roll_abs_p95_deg=float(np.percentile(np.abs(d["roll"][a:b, s]), 95)),
                geometry_contact_pct=pct(d["contact"][a:b, s]), drift=drift(d, s, a, b-1),
                opposite_geometry_contact_pct=pct(d["contact"][a:b, 1-s]),
                both_sole_bottoms_above_3cm_pct=pct((d["height"][a:b] > CONTACT_H).all(axis=1)),
                foot_vz_start_mps=float(d["foot_v"][a, s, 2]), foot_vz_end_mps=float(d["foot_v"][b-1, s, 2]),
                root_vz_start_mps=float(v[0, 2]), root_vz_end_mps=float(v[-1, 2]),
                root_delta_v_xyz_mps=(v[-1] - v[0]).tolist() if len(v) > 1 else None,
                load_contact_pct=pct(load[a:b, s] > LOAD_N) if load is not None else None,
                both_loads_at_most_5n_pct=pct((load[a:b] <= LOAD_N).all(axis=1)) if load is not None else None,
                normal_load_peak_n=float(load[a:b, s].max()) if load is not None else None,
                normal_load_area_proxy_ns=area(load[a:b, s]) if load is not None else None,
                both_feet_normal_load_area_proxy_ns=area(load[a:b].sum(axis=1)) if load is not None else None)


def aligned(ref, raw, s, a, b):
    r, p = (window(d, s, a, b) for d in (ref, raw))
    return dict(start_frame=a, stop_frame_exclusive=b, reference=r, rollout=p,
                delta_rollout_minus_reference=dict(sole_apex_m=p["sole_apex_m"] - r["sole_apex_m"],
                    apex_time_ms=(p["apex_frame"] - r["apex_frame"]) * 20,
                    root_vz_end_mps=p["root_vz_end_mps"] - r["root_vz_end_mps"],
                    drift_cm=p["drift"]["net_cm"] - r["drift"]["net_cm"]) if r else None)


def native(d, mode):
    feet, mid, exc = {}, [], []
    for s, side in enumerate(SIDES):
        st = spans(d["contact"][:, s], 5)
        use, flat, basis = flat_mask(d, s, mode)
        rows = []
        for a, b in st:
            i = int(np.ceil(.25 * (b - a)))
            m = drift(d, s, a+i, b-i) if (b-i) - (a+i) >= 2 else None
            if m is not None:
                mid.append(m["net_cm"])
            exc.append(float(np.ptp(d["pitch"][a:b, s])))
            rows.append(dict(start_frame=a, stop_frame_exclusive=b, mid_25_75=m,
                             whole_stance=drift(d, s, a, b-1)))
        swings = [window(d, s, b, c) | dict(start_frame=b, stop_frame_exclusive=c)
                  for (_, b), (c, _) in zip(st, st[1:]) if c-b >= 3]
        phase_masks = {phase: np.zeros_like(use) for phase in STANCE_PHASES}
        for a, b in spans(d["flat_contact"][:, s], 8):
            for phase, i, j in stance_segments(a, b):
                phase_masks[phase][i:j] = True
        phase_masks["outside_qualified_stance"] = ~np.logical_or.reduce(list(phase_masks.values()))
        feet[side] = dict(stance_runs=rows, bounded_swings=swings,
                          geometric_contact_pct=pct(d["contact"][:, s]),
                          flatness=flat_counts(use, flat) | dict(denominator=basis),
                          flatness_by_native_stance_phase={phase: flat_counts(use & mask, flat)
                                                         for phase, mask in phase_masks.items()})
    flights = spans((d["height"] > CONTACT_H).all(axis=1), 2)
    return dict(feet=feet, w6_r6_mid_drift_cm=percentiles(mid), sole_pitch_excursion_deg=percentiles(exc),
                geometry_flight_runs=flights, geometry_flight_pct=100 * sum(b-a for a, b in flights) / len(d["height"]),
                no_load_runs_5n=None if d["load"] is None else spans((d["load"] <= LOAD_N).all(axis=1)))


def events(mask, rising):
    return np.flatnonzero(np.diff(mask.astype(int)) == (1 if rising else -1)) + 1


def event_comparison(ref, raw, s, rising):
    """A separate same-side, same-type midpoint cell for each reference edge.

    Choose nearest edge (earlier on ties) and disclose all candidates. No reused
    edge of that type, no forced match when absent; this is not inferred substep timing.
    """
    edges = events(ref["contact"][:, s], rising)
    geo, load = events(raw["contact"][:, s], rising), events(raw["load"][:, s] > LOAD_N, rising)
    mids = np.r_[1, (edges[:-1] + edges[1:]) // 2 + 1, len(ref["root"])]
    result = []
    for i, f in enumerate(edges):
        matches = {}
        for label, series in (("geometry", geo), ("load_5n", load)):
            candidates = [int(e) for e in series if mids[i] <= e < mids[i+1]]
            chosen = min(candidates, key=lambda e: (abs(e - f), e)) if candidates else None
            matches[label] = dict(frame=chosen, offset_ms=(chosen-int(f))*20 if chosen is not None else None,
                                  candidate_frames=candidates,
                                  pre_edge_foot_vz_mps=float(raw["foot_v"][chosen-1, s, 2]) if chosen is not None else None)
        a, b = max(0, int(f)-3), min(len(ref["root"]), int(f)+4)
        result.append(dict(reference_transition_frame=int(f), match=matches,
                           reference_pre_edge_foot_vz_mps=float(ref["foot_v"][f-1, s, 2]),
                           same_clock_window=aligned(ref, raw, s, a, b)))
    return result


def ref_phases(ref, raw, mode):
    result = {}
    for s, side in enumerate(SIDES):
        stance, swing = [], []
        # Use D2 flatness bounds for walk/ref6, gait bounds for running push-off/swing.
        bounds = spans(ref[("contact" if mode == "run" else "flat_contact")][:, s], 5 if mode == "run" else 8)
        ru, rf, _ = flat_mask(ref, s, mode)
        pu, pf, _ = flat_mask(raw, s, mode)
        for a, b in bounds:
            phases = {}
            for key, i, j in stance_segments(a, b):
                keep = (np.arange(len(ru)) >= i) & (np.arange(len(ru)) < j)
                phases[key] = aligned(ref, raw, s, i, j) | dict(
                    reference_flatness=flat_counts(ru & keep, rf), rollout_flatness=flat_counts(pu & keep, pf),
                    rollout_orientation_on_reference_clock=flat_counts(keep, pf))
            stance.append(dict(start_frame=a, stop_frame_exclusive=b, left_censored=a == 0,
                               right_censored=b == len(ru), phases=phases))
        for (_, a), (b, _) in zip(bounds, bounds[1:]):
            if b-a < 3:
                continue
            cuts = a + np.arange(5) * (b-a) // 4
            swing.append(dict(whole=aligned(ref, raw, s, a, b), quartiles=[
                aligned(ref, raw, s, int(i), int(j)) for i, j in zip(cuts, cuts[1:])]))
        result[side] = dict(stance=stance, bounded_swing=swing,
                            landing_edges=event_comparison(ref, raw, s, True),
                            toe_off_edges=event_comparison(ref, raw, s, False))
    return result


def first_violation(t, ref, raw, mode):
    bad = t["sub_ankle_margin"] < 0
    ids = np.flatnonzero(bad.any(axis=1))
    first_step = int(ids[0]) if len(ids) else None

    def context(f):
        output = {}
        for name, d in (("reference", ref), ("rollout", raw)):
            feet = {}
            for s, side in enumerate(SIDES):
                use, flat, _ = flat_mask(d, s, mode)
                bounds = next(((a, b) for a, b in spans(d["flat_contact"][:, s], 8) if a <= f < b), None)
                phase, frac = "off_geometric_contact", None
                if bounds:
                    a, b = bounds
                    lo, hi = stance_parts(a, b)
                    phase = "heel_strike" if f < lo else "roll_off_push_off" if f >= hi else "loaded_midstance"
                    frac = (f-a) / (b-a-1)
                elif d["flat_contact"][f, s]:
                    phase = "short_contact"
                feet[side] = dict(phase=phase, stance_phase_fraction=frac, stance_bounds=bounds,
                                  sphere_bottom_m=float(d["height"][f, s]),
                                  a4_denominator_frame=bool(use[f]), orientation_flat=bool(flat[f]),
                                  normal_load_n=None if d["load"] is None else float(d["load"][f, s]))
            output[name] = dict(feet=feet,
                geometry_support=[side for s, side in enumerate(SIDES) if d["flat_contact"][f, s]],
                load_support_5n=None if d["load"] is None else
                    [side for s, side in enumerate(SIDES) if d["load"][f, s] > LOAD_N])
        return dict(frame=f, time_s=float(t["time"][f]), gait=output,
                    raw_pd_target_margin_rad=t["target_ankle_margin"][f].tolist(),
                    reference_margin_rad=t["reference_ankle_margin"][f].tolist(),
                    measured_frame_margin_rad=t["ankle_margin"][f].tolist())

    initial = t["ankle_margin"][0] < 0
    result = dict(initial_violation=context(0) if initial.any() else None,
                  violating_substeps=len(ids), first_violating_substep=None)
    if first_step is not None:
        i = first_step
        dest, step = int(t["sub_frame"][i]), int(t["sub_step"][i])
        clock_frame = dest if step == S.SUBSTEPS else dest-1
        result["first_violating_substep"] = dict(index=i, time_s=float(t["sub_time"][i]),
            sub_frame_destination=dest, sub_step=step, phase_clock_frame=clock_frame,
            violating_tendons=[name for name, failed in zip(TENDONS, bad[i]) if failed],
            value_rad=t["sub_ankle_value"][i].tolist(), margin_rad=t["sub_ankle_margin"][i].tolist(),
            source_frame_and_applied_command_context=context(dest-1), destination_frame_context=context(dest))
    return result


def audit(t, mode):
    ref, raw = stream(t, True), stream(t)
    r, p = native(ref, mode), native(raw, mode)
    base = r["sole_pitch_excursion_deg"]["p50"]
    roll = p["sole_pitch_excursion_deg"]["p50"]
    return dict(frames=len(t["time"]), fps=50, mode=mode, native=dict(reference=r, rollout=p),
                w7_roll_excursion_ratio=roll/base if base and roll is not None else None,
                root_tracking_drift=dict(final_error_xyz_m=(raw["root"][-1] - ref["root"][-1]).tolist(),
                    horizontal_error_m=percentiles(np.linalg.norm(raw["root"][:, :2]-ref["root"][:, :2], axis=1))),
                reference_clock_by_foot=ref_phases(ref, raw, mode),
                reference_flight_windows=[dict(by_foot={side: aligned(ref, raw, s, a, b)
                                                        for s, side in enumerate(SIDES)})
                                          for a, b in r["geometry_flight_runs"]],
                coupled_ankle=first_violation(t, ref, raw, mode))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("run", "walk", "ref6"), required=True)
    for name in ("trace", "sim", "reference", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gates", type=Path, help="optional unchanged fixed-suite gates.json, copied verbatim by value")
    parser.add_argument("--expected-reference-sha256", help="independently pinned SHA256 from suite evidence")
    args = parser.parse_args(argv)
    try:
        sim = json.loads(args.sim.read_text())
        gates = json.loads(args.gates.read_text()) if args.gates else None
        if args.gates and (not isinstance(gates, dict) or gates.get("sim") != sim
                           or not isinstance(gates.get("gates"), dict)):
            raise ValueError("gates.json must correspond to the supplied sim report")
        t, sha = checked_inputs(args.trace, args.reference, sim, args.mode)
        if args.expected_reference_sha256 is not None and sha != args.expected_reference_sha256.lower():
            raise ValueError("reference does not match --expected-reference-sha256")
        result = dict(schema_version=1, diagnostic_only=True, reference_sha256=sha,
                      trace_sha256=S.sha256(args.trace), sim_sha256=S.sha256(args.sim),
                      gates_sha256=S.sha256(args.gates) if args.gates else None,
                      replay_sha256=sim["sha256"], fell_at=sim.get("fell_at"),
                      frozen_gates=gates["gates"] if gates is not None else None,
                      conventions=dict(windows="Same frame indices in both streams, half-open [start, stop). Native swings exclude clip-edge gaps.",
                          w6_r9_contact="Sphere bottom <3 cm; flight both >3 cm for >=2 frames. W6/R6 uses >=5 frame stance.",
                          w7_a4_contact="Corner center <3 cm, >=8 frame stance. Legacy fallback disclosed; only existing scorer decides gates.",
                          stance_partition="Loaded head/tail trims use max(2, round(0.15/0.25 * stance length)); labels are temporal, not measured load.",
                          sampled_load="Per-foot 50 Hz normal-force snapshots; >5 N is diagnostic only. Trapezoidal area over included sample timestamps is a proxy, NOT true substep impulse. Reference loads unavailable.",
                          root_delta_v="Centered finite differences of saved root position (one-sided at endpoints); kinematic velocity-change proxy, not COM momentum or contact impulse.",
                          ankle_alignment="Post-step margin uses recorded substep time. Phase label uses previous 50 Hz sample until destination tick; source frame owns applied target."),
                      **audit(t, args.mode))
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.out.open("x") as f:
            f.write(text)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
