#!/usr/bin/env python3
"""Batch: UMR F1 npz -> PartyMimic npz (50 Hz) -> nine gates, one JSON table.

Usage:
    python tools/f1_umr_batch_gates.py --src data/umr_f1 --out work/umr_pm --table work/umr_gates.json [--lift]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=REPO / "data/umr_f1")
    ap.add_argument("--out", type=Path, default=REPO / "work/umr_pm")
    ap.add_argument("--table", type=Path, default=REPO / "work/umr_gates.json")
    ap.add_argument("--lift", action="store_true")
    ap.add_argument("--only", type=str, default="", help="substring filter on the relative path")
    args = ap.parse_args()

    files = sorted(args.src.rglob("*.npz"))
    if args.only:
        files = [f for f in files if args.only in str(f.relative_to(args.src))]
    rows = []
    gate_dir = args.out / "_gates"
    gate_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        rel = f.relative_to(args.src)
        out = args.out / rel
        meta_p = Path(str(out) + ".json")
        if not out.exists():
            cmd = [PY, str(REPO / "tools/f1_umr_to_pm_npz.py"), "--npz", str(f), "--out", str(out)]
            if args.lift:
                cmd.append("--lift")
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print("CONVERT FAIL", rel, r.stderr[-500:], flush=True)
                rows.append({"clip": str(rel), "convert_error": r.stderr[-500:]})
                continue
        meta = json.loads(meta_p.read_text())
        gj = gate_dir / (str(rel.with_suffix("")) + ".json")
        if not gj.exists():
            gj.parent.mkdir(parents=True, exist_ok=True)
            r = subprocess.run([PY, str(REPO / "tools/check_motion_f1.py"), "--npz", str(out), "--json_out", str(gj)],
                               capture_output=True, text=True)
            if not gj.exists():
                print("GATE FAIL", rel, r.stderr[-500:], flush=True)
        g = json.loads(gj.read_text()) if gj.exists() else {}
        row = {"clip": str(rel), "dur": meta["duration_s"], "fps_in": meta["fps_in"],
               "v_mean": meta["speed_mps"]["mean"], "v_p95": meta["speed_mps"]["p95"],
               "net_over_path": (meta["speed_mps"]["net_disp_m"] / meta["speed_mps"]["path_m"]) if meta["speed_mps"]["path_m"] > 0 else 0.0,
               "sole_z_min": meta["sole_z_final"]["min"], "root_z_min": meta["root_z"]["min"],
               "gates": g}
        rows.append(row)
        if g:
            fl = g.get("foot_flatness", {})
            print(f"{str(rel)[-70:]:70s} {row['dur']:6.2f}s v={row['v_mean']:5.2f} "
                  f"PASS={g['overall_pass']} flat={fl.get('left',{}).get('flat_pct',0):5.1f}/{fl.get('right',{}).get('flat_pct',0):5.1f} "
                  f"gr={g['ground']['min_foot_z_m']:+.3f} self={g['self_penetration']['min_pair_distance_m']:+.3f} "
                  f"lim={g['joint_limits']['violations']} vel={len(g['joint_velocities']['exceeding'])} "
                  f"arm={g['arm_quality']['any_sat_pct']:.1f} st={g['stance_openness']['ds_gap_over_hipw']['mean']:.2f}/{g['stance_openness']['ds_gap_over_hipw']['p5']:.2f}/{g['stance_openness']['both_hiproll_adducted']['pct']:.1f}",
                  flush=True)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    n_pass = sum(1 for r in rows if r.get("gates", {}).get("overall_pass"))
    print(f"DONE {len(rows)} clips, {n_pass} pass nine gates -> {args.table}")


if __name__ == "__main__":
    main()
