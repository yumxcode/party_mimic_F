#!/usr/bin/env python3
"""E6 unified library: walk library (v7 or e4) + run library e1 + dance v6, with acceptance reference dirs.
Usage: python work/build_unified_e6.py --walk v7|e4 --tag f1_all_e6
"""
import argparse, json, shutil
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("--walk", default="v7"); ap.add_argument("--tag", default="f1_all_e6"); a = ap.parse_args()
walk_dir = REPO / ("data/motions/f1_walk" if a.walk == "v7" else "data/motions/f1_walk_e4")
walk_ref = "v7" if a.walk == "v7" else "e4"
out = REPO / "data/motions" / a.tag; out.mkdir(exist_ok=True)
for f in out.glob("*.npz"): f.unlink()
m = []
for cat, d in (("walk", walk_dir), ("run", REPO / "data/motions/f1_run_e1"), ("dance", REPO / "data/motions/f1")):
    for f in sorted(d.glob("*.npz")):
        shutil.copy(f, out / f.name)
    if cat != "dance":
        for r in json.load(open(d / "manifest.json")):
            r = dict(r); r["skill"] = cat; m.append(r)
    else:
        for f in sorted(d.glob("*.npz")):
            m.append({"name": f.stem, "skill": "dance", "origin": "GMR v6 (舞蹈线, 不变)", "recipe": "v6"})
json.dump(m, open(out / "manifest.json", "w"), indent=1, ensure_ascii=False)
print(a.tag, len(m), "clips:", {c: sum(1 for r in m if r["skill"] == c) for c in ("walk", "run", "dance")})
# acceptance references for the unified: dance accept (v6) + walk accept/holdout (v7 or e4) + run accept/holdout (e1)
refs = REPO / "data/testsets" / f"{a.tag}_refs"
if refs.exists(): shutil.rmtree(refs)
for name, srcs in (("f1_dance_accept", ["data/testsets/f1_dance_accept"]), ("f1_walk_accept", [f"data/testsets/f1_walk_accept{'' if walk_ref == 'v7' else '_e4'}"]),
                   ("f1_walk_holdout", [f"data/testsets/f1_walk_holdout{'' if walk_ref == 'v7' else '_e4'}"]), ("f1_run_accept", ["data/testsets/f1_run_accept_e1"]), ("f1_run_holdout", ["data/testsets/f1_run_holdout_e1"])):
    (refs / name).mkdir(parents=True)
    for s in srcs:
        for f in (REPO / s).glob("*.npz"): shutil.copy(f, refs / name / f.name)
    print(name, len(list((refs / name).glob('*.npz'))))
