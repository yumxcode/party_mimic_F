#!/usr/bin/env python3
"""cmd-generator library from the UMR e4ea1c0 additions: convert -> walk/run recipe -> nine gates -> library.

Groups (data/umr_f1): from_g1_walk (29 CMU / HDM05 full walking trials), cmu_slow_top25 (25) -> walk;
s2_l (13 LAFAN1 run windows), stage2_in (14 ACCAD run turns + 2 mixed) -> run.

Pipeline = the one that built the tracker's walk v7 / run e1g libraries (docs/walk_run_gates.md), unchanged:
  1. tools/f1_umr_to_pm_npz.py           qpos (T,36) -> PartyMimic npz at 50 Hz (joint permutation, pelvis FK)
  2. tools/f1_walkrun_recipe.py          v7 flags (widen 9 deg, flatten thr 3/2 factor 0.1, smooth 11, lift);
                                         run groups add --plant_flight bridge_final (as the e1g run library)
  3. tools/f1_build_walk_run_library.py  nine gates (thresholds unchanged, walk/run口径), whole clip or 4 s windows
Output: data/motions/f1_walk_cmd, data/motions/f1_run_cmd (+ manifest.json), work/cmd_rejected.json,
        work/cmd_data_build.json (per-clip recipe summaries and timings).

Usage: python tools/f1_cmd_data_build.py [--only group,group] [--recipe_dir work/umr_pm_rec/cmd]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
WALK_GROUPS = ("from_g1_walk", "cmu_slow_top25")
RUN_GROUPS = ("s2_l", "stage2_in")
V7 = ["--widen_deg", "9", "--smooth", "11", "--pitch_thr_deg", "3", "--roll_thr_deg", "2", "--factor", "0.1"]


def run(cmd, tail=3):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL", " ".join(str(c) for c in cmd[:4]), r.stderr[-800:], flush=True)
    else:
        print(r.stdout.strip().splitlines()[-tail:], flush=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=REPO / "data/umr_f1")
    ap.add_argument("--pm_dir", type=Path, default=REPO / "work/umr_pm")
    ap.add_argument("--recipe_dir", type=Path, default=REPO / "work/umr_pm_rec/cmd")
    ap.add_argument("--only", default="")
    ap.add_argument("--lib_suffix", default="_cmd")
    args = ap.parse_args()
    groups = WALK_GROUPS + RUN_GROUPS
    if args.only:
        keep = {g for g in args.only.split(",") if g}
        groups = tuple(g for g in groups if g in keep)
    summary = {}
    for g in groups:
        flags = V7 + (["--plant_flight", "bridge_final"] if g in RUN_GROUPS else [])
        for src in sorted((args.src / g).glob("*.npz")):
            pm = args.pm_dir / g / src.name
            rec = args.recipe_dir / g / src.name
            t0 = time.time()
            if not pm.exists():
                pm.parent.mkdir(parents=True, exist_ok=True)
                if not run([PY, str(REPO / "tools/f1_umr_to_pm_npz.py"), "--npz", str(src), "--out", str(pm)], tail=1):
                    continue
            t1 = time.time()
            if not rec.exists():
                rec.parent.mkdir(parents=True, exist_ok=True)
                if not run([PY, str(REPO / "tools/f1_walkrun_recipe.py"), "--npz", str(pm), "--out", str(rec)] + flags, tail=1):
                    continue
            t2 = time.time()
            js = Path(str(rec) + ".json")
            summary[f"{g}/{src.stem}"] = {"convert_s": round(t1 - t0, 1), "recipe_s": round(t2 - t1, 1),
                                          "recipe": json.loads(js.read_text()) if js.exists() else None}
            print(f"[{g}] {src.stem}: convert {t1 - t0:.1f}s recipe {t2 - t1:.1f}s", flush=True)
    (REPO / "work/cmd_data_build.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    ok = run([PY, str(REPO / "tools/f1_build_walk_run_library.py"), "--recipe_dir", str(args.recipe_dir),
              "--walk_groups", ",".join(WALK_GROUPS), "--run_groups", ",".join(RUN_GROUPS),
              "--lib_suffix", args.lib_suffix, "--rejected_json", str(REPO / "work/cmd_rejected.json")], tail=4)
    print("BUILD", "ok" if ok else "FAILED")


if __name__ == "__main__":
    main()
