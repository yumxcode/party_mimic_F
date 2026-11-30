#!/usr/bin/env python3
"""E1 (single variable: --plant_flight hold -> bridge): rebuild the run references of the v7 run library
from the same raw PM inputs with every other v7 setting unchanged; measure flight consistency and the
nine gates against the v7 (hold) outputs; then build the library with the same hold-outs into a
separate root so data/motions (v7 baseline) is untouched.

Usage: python work/e1_bridge_build.py [--holdouts a,b] [--lib]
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
sys.path.insert(0, str(REPO / "work"))
import f1_flight_consistency as FC  # noqa: E402
from e1_factorial import pm_inputs  # noqa: E402

V7 = ["--widen_deg", "9", "--smooth", "11", "--pitch_thr_deg", "3", "--roll_thr_deg", "2", "--factor", "0.1"]
RAW = REPO / "work/umr_pm"
V7_OUT = REPO / "work/umr_pm_rec/w9v7"
MODE = "bridge"
E1_OUT = REPO / "work/umr_pm_rec/e1bridge"
PY = sys.executable


def summ(rows):
    fitted = [a for x in rows for a in x["arcs"] if "a_z" in a]
    tot = sum(x["frames"] for x in rows)
    fl = sum(x["flight_frames"] for x in rows)
    return {"clips": len(rows), "duration_s": tot / 50, "flight_s": fl / 50, "flight_pct": 100 * fl / max(tot, 1),
            "flight_runs": sum(x["flight_runs"] for x in rows), "fitted_runs": len(fitted),
            "a_z_median": float(np.median([a["a_z"] for a in fitted])) if fitted else None,
            "a_z_p10": float(np.percentile([a["a_z"] for a in fitted], 10)) if fitted else None,
            "a_z_p90": float(np.percentile([a["a_z"] for a in fitted], 90)) if fitted else None,
            "n_consistent": int(sum(1 for a in fitted if abs(a["a_z"] + FC.G) <= 2.0)),
            "z_ptp_median_cm": float(np.median([a["z_ptp_cm"] for a in fitted])) if fitted else None,
            "v0_median_mps": float(np.median([a["v_z0"] for a in fitted])) if fitted else None}


def gates(npz: Path) -> dict:
    out = Path(str(npz) + ".e1gates.json")
    subprocess.run([PY, str(REPO / "tools/check_motion_f1.py"), "--npz", str(npz), "--json_out", str(out)], capture_output=True, text=True)
    try:
        return json.load(open(out))
    except Exception:  # noqa: BLE001
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdouts", default="cmu_run/CMU_run_accM_C4_weichai_f1_29,accad_running/C7_run_backwards_weichai_f1_29")  # rel paths for the raw inputs
    ap.add_argument("--lib", action="store_true")
    ap.add_argument("--mode", default="bridge")
    ap.add_argument("--name", default="")
    ap.add_argument("--extra", default="")
    args = ap.parse_args()
    global MODE, E1_OUT
    MODE = args.mode
    NAME = args.name or MODE
    E1_OUT = REPO / f"work/umr_pm_rec/{NAME}"
    clips = pm_inputs(REPO / "data/motions/f1_run/manifest.json")
    for h in args.holdouts.split(","):
        clips.append(({"name": Path(h).stem, "holdout": True}, RAW / f"{h}.npz"))
    print(f"{len(clips)} inputs (33 library + holdouts)")
    res = {"v7": [], "e1": []}
    for r, src in clips:
        rel = src.relative_to(RAW)
        outs = {"v7": V7_OUT / rel, "e1": E1_OUT / rel}
        if not outs["e1"].exists():
            outs["e1"].parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.run([PY, str(REPO / "tools/f1_walkrun_recipe.py"), "--npz", str(src), "--out", str(outs["e1"])] + V7 + ["--plant_flight", MODE] + args.extra.split(), capture_output=True, text=True)
            if p.returncode != 0:
                print("recipe failed", rel, p.stderr[-300:])
                continue
        row = {"name": r["name"], "rel": str(rel)}
        for k in ("v7", "e1"):
            if outs[k].exists():
                fc = FC.flight_consistency(outs[k])
                rep = json.load(open(str(outs[k]) + ".json"))
                row[k] = {"fc": fc, "flat": [rep["after"]["flatness"]["left"]["flat_pct"], rep["after"]["flatness"]["right"]["flat_pct"]],
                          "plant_lower_mean_cm": (rep["plant"]["lowered_m"]["mean"] * 100) if rep.get("plant") else None,
                          "bridged_runs": (rep["plant"].get("bridged_flight_runs") if rep.get("plant") else None),
                          "speed": rep["speed_mps"]["mean"], "lift_max_cm": rep["lift"]["max_lift_m"] * 100}
                res[k].append(fc)
        if "v7" in row and "e1" in row:
            g = gates(outs["e1"])
            row["e1_gates_pass"] = g.get("pass", g.get("all_pass"))
            row["e1_gate7"] = {s: (g.get("gates", {}).get("gate7", {}) or {}) for s in ("left", "right")} if isinstance(g.get("gates", {}).get("gate7"), dict) else None
            print(f"{r['name'][:40]:40s} v7 flight {row['v7']['fc']['flight_pct']:5.1f}% a_z {row['v7']['fc']['a_z_median'] if row['v7']['fc']['a_z_median'] is not None else float('nan'):6.1f} flat {row['v7']['flat'][0]:3.0f}/{row['v7']['flat'][1]:3.0f} | e1 flight {row['e1']['fc']['flight_pct']:5.1f}% a_z {row['e1']['fc']['a_z_median'] if row['e1']['fc']['a_z_median'] is not None else float('nan'):6.1f} consist {row['e1']['fc']['n_consistent(|a_z+g|<=2)']}/{row['e1']['fc']['fitted_runs']} bridged {row['e1']['bridged_runs']} flat {row['e1']['flat'][0]:3.0f}/{row['e1']['flat'][1]:3.0f} lift {row['e1']['lift_max_cm']:.1f}cm", flush=True)
        (E1_OUT / "_e1_rows.json").write_text(json.dumps(res, indent=1, default=float))
    s7, s1 = summ(res["v7"]), summ(res["e1"])
    print("\nSUMMARY v7 (hold):", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s7.items()}))
    print("SUMMARY e1 (bridge):", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s1.items()}))
    (E1_OUT / "_e1_summary.json").write_text(json.dumps({"v7": s7, "e1": s1}, indent=1))
    if args.lib:
        cmd = [PY, str(REPO / "tools/f1_build_walk_run_library.py"), "--recipe_dir", str(E1_OUT), "--out_root", str(REPO / f"work/{NAME}_lib"),
               "--test_root", str(REPO / f"work/{NAME}_lib/testsets"), "--holdout", ",".join(Path(h).stem for h in args.holdouts.split(","))]
        p = subprocess.run(cmd, capture_output=True, text=True)
        print(p.stdout[-3000:], p.stderr[-2000:])


if __name__ == "__main__":
    main()
