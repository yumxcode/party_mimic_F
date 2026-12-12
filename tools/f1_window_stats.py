#!/usr/bin/env python3
"""Whole-clip and per-window pitch_rel / com_x_rel of a replay npz (tools/f1_sim2real_metrics.py --out_npz).

pitch_rel = pitch - pitch_ref (deg; the tool's convention: positive = the robot leans further forward / nose-down
than the reference), com_x_rel = com_x - com_x_ref (cm; positive = the robot's CoM is further forward than the
reference's, in the frame the tool uses for com_x).

usage: python tools/f1_window_stats.py --window 150 225 a.npz b.npz ... [--json out.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def stats(z, a: int, b: int) -> dict:
    pr = np.degrees(z["pitch"] - z["pitch_ref"])
    cx = (z["com_x"] - z["com_x_ref"]) * 100.0
    n = len(pr)
    b = min(b, n - 1)
    w = slice(a, b + 1)
    return dict(
        frames=int(n),
        pitch_rel_mean_deg=float(pr.mean()),
        com_x_rel_mean_cm=float(cx.mean()),
        window=[a, b],
        w_pitch_rel_mean_deg=float(pr[w].mean()),
        w_pitch_rel_min_deg=float(pr[w].min()),
        w_pitch_rel_max_deg=float(pr[w].max()),
        w_com_x_rel_mean_cm=float(cx[w].mean()),
        w_com_x_rel_min_cm=float(cx[w].min()),
        w_com_x_rel_max_cm=float(cx[w].max()),
        pitch_mean_deg=float(np.degrees(z["pitch"]).mean()),
        pitch_ref_mean_deg=float(np.degrees(z["pitch_ref"]).mean()),
        w_pitch_mean_deg=float(np.degrees(z["pitch"][w]).mean()),
        w_pitch_ref_mean_deg=float(np.degrees(z["pitch_ref"][w]).mean()),
    )


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if a != "--window" and a != "--json"]
    a, b = 0, 10**9
    out = None
    if "--window" in argv:
        i = argv.index("--window")
        a, b = int(argv[i + 1]), int(argv[i + 2])
        args = [x for x in args if x not in (argv[i + 1], argv[i + 2])]
    if "--json" in argv:
        out = args[-1]
        args = args[:-1]
    res = dict()
    print("%-46s %7s %8s %9s | %8s %8s %8s %9s" % (
        "replay", "frames", "pitchRel", "comX cm", "w pitch", "w min", "w max", "w comX"))
    for p in args:
        if p.endswith("_motion.npz"):  # the *_motion.npz / *_ref_motion.npz exports carry no per-frame arrays
            continue
        z = np.load(p)
        s = stats(z, a, b)
        res[Path(p).name] = s
        print("%-46s %7d %8.2f %9.2f | %8.2f %8.2f %8.2f %9.2f" % (
            Path(p).name[:46], s["frames"], s["pitch_rel_mean_deg"], s["com_x_rel_mean_cm"],
            s["w_pitch_rel_mean_deg"], s["w_pitch_rel_min_deg"], s["w_pitch_rel_max_deg"], s["w_com_x_rel_mean_cm"]))
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
