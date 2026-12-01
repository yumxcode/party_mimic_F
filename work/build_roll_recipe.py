#!/usr/bin/env python3
"""Build the bounded-roll walk/run recipe outputs (S14): arm clean-up, hip-roll abduction 9 deg, per-frame root
grounding with the ballistic flight bridge (--plant_flight bridge_final), stance-sole compression with a
GENEROUS threshold (pitch > --thr_p, roll > --thr_r compressed by --fac, stance only, no swing padding) so
the heel-strike / toe-off roll is preserved while a toe-down mid-stance is bounded, final lift.

Usage: python work/build_roll_recipe.py --thr_p 10 --thr_r 8 --fac 0.3 --suffix roll10
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def is_pm(f):
    try:
        d = np.load(f)
        return "joint_names" in d and "body_pos_w" in d
    except Exception:  # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr_p", type=float, default=10.0)
    ap.add_argument("--thr_r", type=float, default=8.0)
    ap.add_argument("--fac", type=float, default=0.3)
    ap.add_argument("--head", type=float, default=0.15)
    ap.add_argument("--tail", type=float, default=0.25)
    ap.add_argument("--loaded_only", action="store_true", help="pass --loaded_only to the recipe (compress only the loaded phase)")
    ap.add_argument("--suffix", default="roll10")
    args = ap.parse_args()
    flags = ["--widen_deg", "9", "--smooth", "11", "--plant_flight", "bridge_final",
             "--pitch_thr_deg", str(args.thr_p), "--roll_thr_deg", str(args.thr_r), "--factor", str(args.fac), "--flatten_pad", "0"]
    if args.loaded_only:
        flags += ["--loaded_only", "--loaded_head_frac", str(args.head), "--loaded_tail_frac", str(args.tail)]
    cands = {}
    for f in glob.glob(str(REPO / "work/umr_pm/**/*.npz"), recursive=True) + glob.glob(str(REPO / "work/gmr_seg/lafan1_run/*.npz")):
        st = Path(f).stem
        if "_gates" in st or "summary" in st:
            continue
        cands.setdefault(st, []).append(f)
    pm = {}
    for st, fs in cands.items():
        for f in fs:
            if is_pm(f):
                pm[st] = Path(f)
                break

    def base(n):
        return n.rsplit("_w", 1)[0] if n.rsplit("_w", 1)[-1].isdigit() else n

    jobs = [("walk", "data/motions/f1_walk/manifest.json", f"work/umr_pm_rec/{args.suffix}_walk", ["LAFAN_slow_walk1_s2_weichai_f1_29", "Male2_B9_turn_left_90_weichai_f1_29"]),
            ("run", "data/motions/f1_run_e1g/manifest.json", f"work/umr_pm_rec/{args.suffix}_run", ["CMU_run_accM_C4_weichai_f1_29", "C7_run_backwards_weichai_f1_29"])]
    n = 0
    for cat, man, outd, holdouts in jobs:
        names = [r["name"] for r in json.load(open(REPO / man))] + holdouts
        for nm in names:
            src = pm.get(nm) or pm.get(base(nm))
            if src is None:
                print("missing", nm)
                continue
            rel = (Path("gmr_run") / src.name) if "gmr_seg" in str(src) else src.resolve().relative_to((REPO / "work/umr_pm").resolve())
            o = REPO / outd / rel
            if o.exists():
                continue
            o.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.run([sys.executable, str(REPO / "tools/f1_walkrun_recipe.py"), "--npz", str(src), "--out", str(o)] + flags, capture_output=True, text=True)
            if p.returncode != 0:
                print("fail", nm, p.stderr[-200:])
                continue
            n += 1
        print(cat, "outputs:", len(list((REPO / outd).rglob("*.npz"))), flush=True)
    print("recipe runs", n)


if __name__ == "__main__":
    main()
