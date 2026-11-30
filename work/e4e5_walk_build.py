#!/usr/bin/env python3
"""E4 / E5 data-side single-variable rebuilds of the walk library (v7 baseline = data/motions/f1_walk).

E4: --no_plant (no per-frame root grounding), everything else v7.
E5: --no_flatten (no stance-sole flattening), everything else v7.
Both rebuild the same raw inputs (70 library clips + 2 hold-outs) and run the library builder (nine gates,
windows, same hold-outs) into work/e4_lib / work/e5_lib; data/motions stays untouched.

Usage: python work/e4e5_walk_build.py [--variants no_plant,no_flatten]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import f1_flight_consistency as FC  # noqa: E402
import f1_gait_metrics as GM  # noqa: E402

PY = sys.executable
V7 = ["--widen_deg", "9", "--smooth", "11", "--pitch_thr_deg", "3", "--roll_thr_deg", "2", "--factor", "0.1"]
HOLDOUTS = ["LAFAN_slow_walk1_s2_weichai_f1_29", "Male2_B9_turn_left_90_weichai_f1_29"]
ACCEPT = ["B3_walk1_weichai_f1_29", "Male2_B10_turn_left_45_weichai_f1_29", "Female1_B5_walk_backwards_weichai_f1_29", "LAFAN_walk_s1_weichai_f1_29"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="no_plant,no_flatten")
    args = ap.parse_args()
    inputs = json.load(open(REPO / "work/e4_walk_inputs.json"))
    raw = REPO / "work/umr_pm"
    hold_src = {h: next(raw.rglob(f"{h}.npz")) for h in HOLDOUTS}
    for var in args.variants.split(","):
        flag = {"no_plant": "--no_plant", "no_flatten": "--no_flatten"}[var]
        out = REPO / f"work/umr_pm_rec/e_{var}"
        for name, src in list(inputs.items()) + list(hold_src.items()):
            if src is None:
                continue
            src = Path(src)
            rel = src.resolve().relative_to(raw.resolve())
            o = out / rel
            if not o.exists():
                o.parent.mkdir(parents=True, exist_ok=True)
                p = subprocess.run([PY, str(REPO / "tools/f1_walkrun_recipe.py"), "--npz", str(src), "--out", str(o)] + V7 + [flag], capture_output=True, text=True)
                if p.returncode != 0:
                    print("recipe failed", var, rel, p.stderr[-200:])
        lib = REPO / f"work/e_{var}_lib"
        p = subprocess.run([PY, str(REPO / "tools/f1_build_walk_run_library.py"), "--recipe_dir", str(out), "--out_root", str(lib), "--test_root", str(lib / "testsets"),
                            "--holdout", ",".join(HOLDOUTS)], capture_output=True, text=True)
        tail = [l for l in p.stdout.splitlines() if l.startswith(("walk:", "run:"))]
        rej = json.load(open(REPO / "work/walk_run_rejected.json"))
        subprocess.run(["git", "checkout", "work/walk_run_rejected.json"], cwd=REPO)
        (lib / "rejected.json").write_text(json.dumps(rej, indent=1, ensure_ascii=False))
        try:
            man = json.load(open(lib / "f1_walk/manifest.json"))
        except Exception:  # noqa: BLE001
            man = []
        names = {r["name"] for r in man}
        v7 = json.load(open(REPO / "data/motions/f1_walk/manifest.json"))
        print(f"\n== {var}: {tail} | v7: 70 clips / 380.6 s | kept {len(names & {r['name'] for r in v7})} of the v7 clips, new {sorted(names - {r['name'] for r in v7})}, lost {len({r['name'] for r in v7} - names)}")
        reasons = {}
        for r in rej:
            if r.get("reason") != "category":
                reasons.setdefault(r["reason"].split(":")[0] + ":" + r["reason"].split(":")[1][:30] if ":" in r.get("reason", "") else r["reason"], []).append(Path(r["clip"]).stem[:28])
        for k, v in sorted(reasons.items(), key=lambda kv: -len(kv[1]))[:6]:
            print(f"   rejected {k}: {len(v)} e.g. {v[:3]}")
        # acceptance / hold-out references: gates on the whole recipe output + gait metrics
        print("   refs (whole recipe output): flat L/R | gates pass | slip p50/p90 cm | cadence | flat% raw-rec")
        for c in ACCEPT + HOLDOUTS:
            srcs = list(out.rglob(f"{c}.npz"))
            if not srcs:
                print(f"   {c[:34]:34s} (no output)"); continue
            f = srcs[0]
            rep = json.load(open(str(f) + ".json"))
            g = GM.gait_metrics(f)
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                gj = Path(td) / "g.json"
                subprocess.run([PY, str(REPO / "tools/check_motion_f1.py"), "--npz", str(f), "--json_out", str(gj)], capture_output=True)
                try:
                    G = json.load(open(gj)); ok = G.get("overall_pass"); fails = [k for k in ("ground","self_penetration","joint_limits","joint_velocities","root_height","continuity","foot_flatness","arm_quality","stance_openness") if isinstance(G.get(k), dict) and G[k].get("pass") is False]
                except Exception:  # noqa: BLE001
                    ok = None; fails = ["?"]
            fl = rep["after"]["flatness"]
            print(f"   {c[:34]:34s} {fl['left']['flat_pct']:3.0f}/{fl['right']['flat_pct']:3.0f} | pass={ok} {fails} | {g['slip_mid_drift_cm_p50']:.1f}/{g['slip_mid_drift_cm_p90']:.1f} | {g['cadence_steps_per_s']:.2f}")


if __name__ == "__main__":
    main()
