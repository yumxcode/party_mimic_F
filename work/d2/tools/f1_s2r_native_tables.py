#!/usr/bin/env python3
"""Markdown table of the native-stack (mjlab / MuJoCo-Warp) perturbed replays written by
scripts/f1_ucloud_native_scan_fix2.sh: <dir>/<tag>__<condition>.json of tools/f1_native_replay_fix2.py.

usage: python tools/f1_s2r_native_tables.py --dir <native dir> --tag old="A22" --tag <tag>=<label> [...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDS = [("nom", "nominal"), ("pitch-2.0", "pitch −2°"), ("pitch-1.0", "pitch −1°"), ("pitch-0.5", "pitch −0.5°"),
         ("pitch-0.25", "pitch −0.25°"), ("pitch0.25", "pitch +0.25°"), ("pitch0.5", "pitch +0.5°"), ("pitch1.0", "pitch +1°"),
         ("pitch2.0", "pitch +2°"), ("noise_s0", "obs noise s0"), ("noise_s1", "obs noise s1"), ("noise_s2", "obs noise s2"),
         ("fric0.4", "friction 0.4"), ("fric0.3", "friction 0.3"), ("com0.56", "CoM back 0.56 cm"), ("com1.5", "CoM back 1.5 cm"),
         ("com2.6", "CoM back 2.6 cm"), ("com3.2", "CoM back 3.2 cm")]


def cell(d: dict | None, kind: str) -> str:
    if d is None:
        return "n/a"
    if not d["success"]:
        return f"FELL@{d['frames_played'] + 1}"
    if kind == "full":
        return f"je {d['joint_err_rad']:.4f}, pr {d['pitch_rel_mean_deg']:+.2f}°, drift {d['drift_end_norm_cm']:.1f} cm"
    if kind == "lean":
        return f"{d['pitch_rel_mean_deg']:+.2f}° / {d['drift_end_norm_cm']:.1f} cm / je {d['joint_err_rad']:.4f}"
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", action="append", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    tags = [t.split("=", 1) for t in args.tag]
    for kind, title in (("full", "status (FELL@frame) or joint_err / pitch_rel / end drift"),
                        ("lean", "pitch_rel deg / end drift cm / joint_err of the completed runs")):
        print(f"\n**Native stack (mjlab / MuJoCo-Warp): {title}**\n")
        print("| condition | " + " | ".join(lab for _, lab in tags) + " |")
        print("|---|" + "---|" * len(tags))
        for cond, name in CONDS:
            row = []
            for t, _ in tags:
                p = d / f"{t}__{cond}.json"
                row.append(cell(json.loads(p.read_text()) if p.exists() else None, kind))
            print(f"| {name} | " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
