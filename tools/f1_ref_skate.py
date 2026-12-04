#!/usr/bin/env python3
"""Stance-foot skating of a reference stream (and of the robot) in a closed-loop rollout or a motion npz.

Stance = foot (ankle_roll body origin) below the per-clip floor quantile (5 %) + 2 cm, runs >= 5 frames, the first
and last 2 frames of a run dropped (touch-down / lift-off). Per run: world horizontal displacement of the foot
(slip per stance, cm) and mean speed; per segment: mean stance speed (m/s), p90, slip per stance (cm), the
hip_pitch swing amplitude per step (max - min within a gait cycle, rad) and the cadence (steps/s from the
alternating foot-contact onsets).

    python tools/f1_ref_skate.py --rollout eval/locogen_v1e/cmd/walk_speeds.npz --json eval/locogen_v1e/cmd/walk_speeds_skate.json
    python tools/f1_ref_skate.py --motion data/motions/f1_walk/B3_walk1_weichai_f1_29.npz   # a real clip, for reference

A real retargeted clip slides ~1-3 cm per stance; the gate used for the generator is mean stance speed <= 0.1 m/s.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from f1_ref_stream import RefStream, load_motion_npz  # noqa: E402
from f1_sim2sim import fk_body_pos  # noqa: E402

DT = 0.02
FEET = ("left_ankle_roll", "right_ankle_roll")
HIP_PITCH = ("left_hip_pitch_joint", "right_hip_pitch_joint")


def stance_runs(z, min_len=5, margin=0.005, q=0.05):
    floor = np.quantile(z, q)
    m = z < floor + margin
    runs, start = [], None
    for i, v in enumerate(m):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= min_len:
                runs.append((start + 1, i - 1))
            start = None
    if start is not None and len(m) - start >= min_len:
        runs.append((start + 1, len(m) - 1))
    return runs


MIN_LEN = 5


def skate_stats(feet, q, names, lo, hi):
    """feet (T,2,3) world, q (T,29): stance speeds / slips / hip swing / cadence over frames [lo, hi)"""
    out = {"stance_speed_mean": [], "stance_slip_cm": [], "stance_runs": 0}
    for s in range(2):
        for a, b in stance_runs(feet[lo:hi, s, 2], min_len=MIN_LEN):
            a, b = a + lo, b + lo
            if b - a < 3:
                continue
            d = np.linalg.norm(feet[b - 1, s, :2] - feet[a, s, :2])
            out["stance_slip_cm"].append(d * 100)
            out["stance_speed_mean"].append(d / ((b - 1 - a) * DT))
            out["stance_runs"] += 1
    # hip pitch swing amplitude per half cycle (left foot onsets), cadence from the left onsets
    hp = q[lo:hi, [names.index(n) for n in HIP_PITCH]]
    z = feet[lo:hi, :, 2]
    onsets = []
    for s in range(2):
        runs = stance_runs(z[:, s], min_len=MIN_LEN, margin=0.005)
        onsets += [a for a, _ in runs]
    onsets = sorted(onsets)
    swing = []
    for a, b in zip(onsets[:-1], onsets[1:]):
        if b - a >= 8:
            swing.append(float(hp[a:b].max() - hp[a:b].min()))
    res = {"stance_speed_mean_m_s": float(np.mean(out["stance_speed_mean"])) if out["stance_speed_mean"] else None,
           "stance_speed_p90_m_s": float(np.percentile(out["stance_speed_mean"], 90)) if out["stance_speed_mean"] else None,
           "slip_per_stance_cm": float(np.mean(out["stance_slip_cm"])) if out["stance_slip_cm"] else None,
           "slip_per_stance_p90_cm": float(np.percentile(out["stance_slip_cm"], 90)) if out["stance_slip_cm"] else None,
           "stance_runs": out["stance_runs"], "hip_pitch_swing_rad": float(np.median(swing)) if swing else None,
           "cadence_steps_per_s": float(len(onsets) / 2 / ((hi - lo) * DT)) if len(onsets) >= 2 else None}
    return res


def analyse(stream_arrays, names, segments=None):
    rp, rq, q = stream_arrays
    feet = fk_body_pos(REPO / "assets/f1/f1_party.xml", names, FEET, rp, rq, q)
    res = {}
    if segments is None:
        segments = {"all": (0, len(q))}
    for lab, (lo, hi) in segments.items():
        hi = min(hi, len(q))
        if hi - lo < 50:
            continue
        res[lab] = skate_stats(feet, q, names, lo, hi)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", default=None, help="closed-loop npz (ref_* = reference stream, q/root = robot)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--motion", default=None, help="a PartyMimic motion npz (real clip) for comparison")
    ap.add_argument("--robot", action="store_true", help="also the robot's own feet (needs body_pos of the feet: not stored) -- skipped")
    ap.add_argument("--min_len", type=int, default=5, help="stance run length (frames); 3 for running (brief contacts)")
    a = ap.parse_args()
    global MIN_LEN
    MIN_LEN = a.min_len
    out = {}
    if a.motion:
        p, quat, j, names = load_motion_npz(a.motion)
        names = names or [str(x) for x in np.load(a.motion)["joint_names"]]
        out[str(a.motion)] = analyse((p, quat, j), names)
    if a.rollout:
        d = np.load(a.rollout, allow_pickle=True)
        names = [str(x) for x in d["joint_names"]]
        segs = {}
        js = Path(a.rollout).with_suffix(".json")
        if js.exists():
            for s in json.loads(js.read_text()).get("segments", []):
                fa, fb = s["f"]
                segs[s["label"]] = (fa + 50 if s.get("kind") == "gen" else fa, fb)
        if not segs:
            src = d["src"]
            change = np.nonzero(src[1:] != src[:-1])[0] + 1
            bounds = [0, *change.tolist(), len(src)]
            segs = {f"seg{i}_{src[lo]}": (lo, hi) for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:]))}
        out["reference_stream"] = analyse((d["ref_rp"], d["ref_rq"], d["ref_q"]), names, segs)
        out["robot"] = analyse((d["root_pos"], d["root_quat"], d["q"]), names, segs)
    txt = json.dumps(out, indent=1)
    if a.json:
        Path(a.json).write_text(txt)
    for k, v in out.items():
        print(f"== {k}")
        for lab, r in v.items():
            if r["stance_runs"] == 0:
                print(f"   {lab:28s} no stance")
                continue
            print(f"   {lab:28s} stance v_mean {r['stance_speed_mean_m_s']:.3f} p90 {r['stance_speed_p90_m_s']:.3f} m/s | slip/stance {r['slip_per_stance_cm']:.1f} cm (p90 {r['slip_per_stance_p90_cm']:.1f}) | hip swing {r['hip_pitch_swing_rad'] if r['hip_pitch_swing_rad'] is None else round(r['hip_pitch_swing_rad'], 2)} rad | cadence {r['cadence_steps_per_s'] if r['cadence_steps_per_s'] is None else round(r['cadence_steps_per_s'], 2)}/s | runs {r['stance_runs']}")


if __name__ == "__main__":
    main()
