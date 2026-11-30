#!/usr/bin/env python3
"""Mid-stance flatness calibration (S13): sole flatness on stance runs with the first/last k frames trimmed.

For each npz (reference or rollout) the gate-7 sole angles (pitch/roll of the four sole corners via FK, same
definition as tools/f1_walkrun_recipe.pr_angles) are computed per frame; stance runs are contact runs >= 5
frames (gate 7 definition, contact_h 3 cm); flatness is the share of frames with |pitch| <= 10 deg and
|roll| <= 8 deg over the trimmed stance frames. Reports per clip for k = 0..3 plus the mean sole pitch in
the first / last frame of each stance run (heel-strike / toe-off roll).

Usage: python work/flatness_calib.py --dirs work/umr_pm_rec/roll_walk work/umr_pm_rec/roll_run --out work/flatness_calib.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import check_motion_f1 as C  # noqa: E402
import f1_gait_metrics as GM  # noqa: E402
import f1_walkrun_recipe as R  # noqa: E402

_FK = None


def angles_from_soles(npz: Path):
    global _FK
    if _FK is None:
        _FK = R.FK()
    fk = _FK
    d = np.load(npz)
    names = [str(x) for x in d["joint_names"]]
    jp = d["joint_pos"][:, [names.index(n) for n in R.MJ]].astype(np.float64)
    rp = d["body_pos_w"][:, 0].astype(np.float64)
    rq = d["body_quat_w"][:, 0].astype(np.float64)
    rq /= np.linalg.norm(rq, axis=1, keepdims=True)
    T = len(jp)
    pr = {s: np.zeros((T, 2)) for s in ("left", "right")}
    minz = {s: np.zeros(T) for s in ("left", "right")}
    for t in range(T):
        so = fk.soles(rp[t], rq[t], jp[t])
        for s in ("left", "right"):
            cz = so[s]
            pr[s][t] = R.pr_angles(cz)
            minz[s][t] = cz[:, 2].min() - C.FOOT_SPHERE_R
    return pr, minz, T


def mid_flatness(npz: Path, k, contact_h: float = 0.03, stance_min: int = 5):
    """k: int trim (frames) or "loaded": trim the first 15 % / last 25 % of each stance run (>= 2 frames),
    i.e. exclude the heel-strike and roll-off phases and evaluate the loaded mid-stance."""
    pr, minz, T = angles_from_soles(npz)
    flat = []
    roll = {"start": [], "end": []}
    for s in ("left", "right"):
        for a, b in GM.runs_of(minz[s] < contact_h, stance_min):
            n = b - a
            if k == "loaded":
                lo, hi = a + max(2, round(0.15 * n)), b - max(2, round(0.25 * n))
            else:
                lo, hi = a + k, b - k
            if hi > lo:
                p, r = pr[s][lo:hi, 0], pr[s][lo:hi, 1]
                flat.extend(((np.abs(p) <= 10) & (np.abs(r) <= 8)).tolist())
            roll["start"].append(float(pr[s][a, 0]))
            roll["end"].append(float(pr[s][b - 1, 0]))
    return (float(np.mean(flat) * 100) if flat else float("nan"), roll, len(flat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for d in args.dirs:
        rows = []
        for f in sorted(Path(d).rglob("*.npz")):
            row = {"clip": f.stem}
            for k in (0, 1, 2, "loaded"):
                fl, roll, n = mid_flatness(f, k)
                row[f"flat_k{k}"] = fl
                row["frames_k2"] = n
                row["pitch_start_mean"] = float(np.mean(roll["start"])) if roll["start"] else None
                row["pitch_end_mean"] = float(np.mean(roll["end"])) if roll["end"] else None
            rows.append(row)
        ks = [f"flat_k{k}" for k in (0, 1, 2, "loaded")]
        summ = {k: {"n": int(np.sum(~np.isnan([r[k] for r in rows]))), "min": float(np.nanmin([r[k] for r in rows])), "p10": float(np.nanpercentile([r[k] for r in rows], 10)),
                    "median": float(np.nanmedian([r[k] for r in rows])), "share_ge90": float(np.nanmean([r[k] >= 90 for r in rows]) * 100)} for k in ks}
        res[d] = {"summary": summ, "clips": rows}
        print(d, json.dumps({k: {kk: (round(v, 1) if isinstance(v, float) else v) for kk, v in s.items()} for k, s in summ.items()}), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
