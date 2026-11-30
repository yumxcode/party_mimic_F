#!/usr/bin/env python3
"""GMR LAFAN1 locomotion (PartyMimic 50 Hz npz from work/gmr_pm) -> 15 s segments within the F1 speed
envelope -> the SAME walk/run recipe as the UMR data (v7 + --plant_flight bridge_final) -> nine gates ->
per-arc flight consistency. Outputs: work/gmr_rec/<group>/<clip>_s<idx>.npz (+ .json), summary JSON.
No library is written here; tools/f1_build_walk_run_library.py runs on work/gmr_rec afterwards.

Usage: python work/gmr_segments_recipe.py --group lafan1_run [--seg_s 15] [--vmin 1.1] [--vmax 2.2] [--p95max 2.75]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import f1_flight_consistency as FC  # noqa: E402
import f1_gait_metrics as GM  # noqa: E402

PY = sys.executable
V7 = ["--widen_deg", "9", "--smooth", "11", "--pitch_thr_deg", "3", "--roll_thr_deg", "2", "--factor", "0.1", "--plant_flight", "bridge_final"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="lafan1_run")
    ap.add_argument("--seg_s", type=float, default=15.0)
    ap.add_argument("--vmin", type=float, default=1.1)
    ap.add_argument("--vmax", type=float, default=2.2)
    ap.add_argument("--p95max", type=float, default=2.75)
    ap.add_argument("--max_segments", type=int, default=12, help="per source clip")
    args = ap.parse_args()
    src_dir = REPO / "work/gmr_pm" / args.group
    seg_dir = REPO / "work/gmr_seg" / args.group
    rec_dir = REPO / "work/gmr_rec" / args.group
    seg_dir.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for f in sorted(src_dir.glob("*.npz")):
        d = np.load(f)
        fps = float(d["fps"]); T = len(d["joint_pos"])
        p = d["body_pos_w"][:, 0, :2]
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps
        L = int(args.seg_s * fps)
        kept = 0
        for a in range(0, T - L, L):
            s = v[a:a + L]
            if not (args.vmin <= s.mean() <= args.vmax and np.percentile(s, 95) <= args.p95max):
                continue
            if kept >= args.max_segments:
                break
            kept += 1
            name = f"{f.stem}_s{a // L:02d}"
            segp = seg_dir / f"{name}.npz"
            if not segp.exists():
                sub = {k: d[k] for k in d.files}
                for k in ("joint_pos", "body_pos_w", "body_quat_w"):
                    sub[k] = d[k][a:a + L]
                sub["source"] = f"{f.stem} [{a},{a + L})"
                np.savez(segp, **sub)
            outp = rec_dir / f"{name}.npz"
            if not outp.exists():
                r = subprocess.run([PY, str(REPO / "tools/f1_walkrun_recipe.py"), "--npz", str(segp), "--out", str(outp)] + V7, capture_output=True, text=True)
                if r.returncode != 0:
                    print("recipe failed", name, r.stderr[-200:], flush=True)
                    continue
            if not Path(str(outp) + ".gates.json").exists():
                subprocess.run([PY, str(REPO / "tools/check_motion_f1.py"), "--npz", str(outp), "--json_out", str(outp) + ".gates.json"], capture_output=True)
            G = json.load(open(str(outp) + ".gates.json"))
            fails = [k for k in ("ground", "self_penetration", "joint_limits", "joint_velocities", "root_height", "continuity", "foot_flatness", "arm_quality", "stance_openness") if isinstance(G.get(k), dict) and G[k].get("pass") is False]
            fc = FC.flight_consistency(outp)
            g = GM.gait_metrics(outp)
            rep = json.load(open(str(outp) + ".json"))
            summary.append({"clip": name, "v_mean": float(s.mean()), "v_p95": float(np.percentile(s, 95)), "gates_overall": G.get("overall_pass"), "gates_fail": fails,
                            "flight_pct": fc["flight_pct"], "arcs_fitted": fc["fitted_runs"], "arcs_consistent": fc["n_consistent(|a_z+g|<=2)"],
                            "flat_L_R": [rep["after"]["flatness"]["left"]["flat_pct"], rep["after"]["flatness"]["right"]["flat_pct"]],
                            "slip_p50_p90": [g["slip_mid_drift_cm_p50"], g["slip_mid_drift_cm_p90"]], "cadence": g["cadence_steps_per_s"], "adduct": rep["after"]["stance"]["both_adduct_pct"]})
            print(f"{name:28s} v {s.mean():.2f}/{np.percentile(s, 95):.2f} gates {'PASS' if G.get('overall_pass') else fails} | flight {fc['flight_pct']:.1f}% arcs {fc['n_consistent(|a_z+g|<=2)']}/{fc['fitted_runs']} | flat {summary[-1]['flat_L_R'][0]:.0f}/{summary[-1]['flat_L_R'][1]:.0f} slip {g['slip_mid_drift_cm_p50']:.1f}/{g['slip_mid_drift_cm_p90']:.1f} cad {g['cadence_steps_per_s']:.2f} adduct {summary[-1]['adduct']:.1f}", flush=True)
            (rec_dir / "_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    ok = [x for x in summary if x["gates_overall"]]
    print(f"\nDONE {args.group}: {len(summary)} segments, {len(ok)} pass all nine gates; flight s {sum(x['flight_pct'] for x in ok) * args.seg_s / 100:.1f}; consistent arcs {sum(x['arcs_consistent'] for x in ok)}/{sum(x['arcs_fitted'] for x in ok)}")


if __name__ == "__main__":
    main()
