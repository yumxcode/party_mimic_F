#!/usr/bin/env python3
"""E1 diagnostic: which recipe step destroys the ballistic flight arcs of the run references?

Factorial over the three root-height steps of tools/f1_walkrun_recipe.py (plant / flatten / lift) on the
raw PM-format inputs of the run library; everything else at the v7 settings. For every variant the
output is measured with tools/f1_flight_consistency.py (flight time, a_z of the flight arcs, pelvis
peak-to-peak) and the gate-7 flatness / sole-ground statistics of the recipe report.

Usage:
    python work/e1_factorial.py --manifest data/motions/f1_run/manifest.json --out work/e1_factorial.json
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import f1_flight_consistency as FC  # noqa: E402

V7 = ["--widen_deg", "9", "--smooth", "11", "--pitch_thr_deg", "3", "--roll_thr_deg", "2", "--factor", "0.1"]


def pm_inputs(manifest: Path) -> list[tuple[dict, Path]]:
    man = json.load(open(manifest))
    cands: dict[str, list[str]] = {}
    for f in glob.glob(str(REPO / "work/umr_pm/**/*.npz"), recursive=True) + glob.glob(str(REPO / "work/umr_pm_rec/**/*.npz"), recursive=True):
        st = Path(f).stem
        if "_gates" in st or st.endswith("_motion"):
            continue
        cands.setdefault(st, []).append(f)
    pm = {}
    for st, fs in cands.items():
        for f in fs:
            try:
                d = np.load(f)
                if "joint_names" in d and "body_pos_w" in d:
                    pm[st] = Path(f)
                    break
            except Exception:  # noqa: BLE001
                pass
    out = []
    for r in man:
        b = r["name"].rsplit("_w", 1)[0] if r["name"].rsplit("_w", 1)[-1].isdigit() else r["name"]
        if b in pm:
            out.append((r, pm[b]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=REPO / "data/motions/f1_run/manifest.json")
    ap.add_argument("--out", type=Path, default=REPO / "work/e1_factorial.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    clips = pm_inputs(args.manifest)
    if args.limit:
        clips = clips[: args.limit]
    print(f"{len(clips)} raw inputs")
    variants = {}
    with tempfile.TemporaryDirectory() as td:
        for plant, flatten, lift in itertools.product((1, 0), (1, 0), (1, 0)):
            name = f"plant{plant}_flat{flatten}_lift{lift}"
            flags = list(V7) + ([] if plant else ["--no_plant"]) + ([] if flatten else ["--no_flatten"]) + ([] if lift else ["--no_lift"])
            rows, reps = [], []
            for r, src in clips:
                outp = Path(td) / f"{name}__{r['name']}.npz"
                cmd = [sys.executable, str(REPO / "tools/f1_walkrun_recipe.py"), "--npz", str(src), "--out", str(outp)] + flags
                p = subprocess.run(cmd, capture_output=True, text=True)
                if p.returncode != 0:
                    print("recipe failed", name, src.name, p.stderr[-300:])
                    continue
                rows.append(FC.flight_consistency(outp))
                reps.append(json.load(open(str(outp) + ".json")))
            fitted = [a for x in rows for a in x["arcs"] if "a_z" in a]
            tot = sum(x["frames"] for x in rows)
            fl = sum(x["flight_frames"] for x in rows)
            flatL = np.mean([x["after"]["flatness"]["left"]["flat_pct"] for x in reps])
            flatR = np.mean([x["after"]["flatness"]["right"]["flat_pct"] for x in reps])
            variants[name] = {
                "flags": flags, "clips": len(rows), "duration_s": tot / 50, "flight_s": fl / 50, "flight_pct": 100 * fl / max(tot, 1),
                "flight_runs": sum(x["flight_runs"] for x in rows), "fitted_runs": len(fitted),
                "a_z_median": float(np.median([a["a_z"] for a in fitted])) if fitted else None,
                "a_z_p10": float(np.percentile([a["a_z"] for a in fitted], 10)) if fitted else None,
                "a_z_p90": float(np.percentile([a["a_z"] for a in fitted], 90)) if fitted else None,
                "n_consistent": int(sum(1 for a in fitted if abs(a["a_z"] + FC.G) <= 2.0)),
                "z_ptp_median_cm": float(np.median([a["z_ptp_cm"] for a in fitted])) if fitted else None,
                "flat_pct_mean_L_R": [float(flatL), float(flatR)],
                "plant_lower_mean_m": float(np.mean([x["plant"]["lowered_m"]["mean"] for x in reps if x.get("plant")])) if any(x.get("plant") for x in reps) else 0.0,
                "flatten_lift_mean_m": float(np.mean([x["flatten"]["root_lift_m"]["mean"] for x in reps if x.get("flatten")])) if any(x.get("flatten") for x in reps) else 0.0,
                "final_lift_mean_m": float(np.mean([x["lift"]["mean_lift_m"] for x in reps if x.get("lift")])) if any(x.get("lift") for x in reps) else 0.0,
                "final_lift_max_m": float(np.max([x["lift"]["max_lift_m"] for x in reps if x.get("lift")])) if any(x.get("lift") for x in reps) else 0.0,
                "per_clip": [{k: v for k, v in x.items() if k != "arcs"} for x in rows],
            }
            v = variants[name]
            print(f"{name}: flight {v['flight_s']:.1f}s/{v['flight_pct']:.1f}% runs {v['flight_runs']} fitted {v['fitted_runs']} a_z med {v['a_z_median']} consistent {v['n_consistent']} z_ptp {v['z_ptp_median_cm']} flat {flatL:.0f}/{flatR:.0f} plant {v['plant_lower_mean_m']*100:.1f}cm flatlift {v['flatten_lift_mean_m']*100:.1f}cm lift {v['final_lift_mean_m']*100:.2f}/{v['final_lift_max_m']*100:.1f}cm", flush=True)
    args.out.write_text(json.dumps(variants, indent=1, default=float))


if __name__ == "__main__":
    main()
