"""Verify the pinned preparation manifest and materialize only the training rows.

The source split is decided upstream before windowing; this step never adds old or held-out motions.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
from pathlib import Path

PIN = "96221e13b3c792d0f717992dd221d4821ff56639"
CHARLES = "55e01e0b133c2931d2bd55b211b80d85145d826b6dda83ea6ec64d7868b94ca7"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(manifest_path: Path, out: Path):
    root = manifest_path.resolve().parent
    manifest = json.loads(manifest_path.read_text())
    if manifest["umr_latest"] != PIN or manifest["reference_diagnostics"]:
        raise ValueError("wrong pin or missing/invalid reference: " + repr(manifest.get("reference_diagnostics")))
    inventory = json.loads((root / "inventory.json").read_text())
    if inventory["upstream"].get("pin_diagnostic"):
        raise ValueError(repr(inventory["upstream"]["pin_diagnostic"]))
    raw = {r["path"]: r for r in inventory["sources"]}
    reserved = {r["source_group"] for r in raw.values() if r["split"] != "candidate"}
    val_sha = {r["sha256"] for r in manifest["holdout"]}
    names, validated, frames = set(), [], collections.Counter()
    for r in manifest["train"]:
        path = (root / r["path"]).resolve(strict=True)
        cat = r["category"]
        if not path.is_relative_to(root / "train" / cat) or sha(path) != r["sha256"] or r["sha256"] in val_sha:
            raise ValueError(f"invalid payload {r}")
        if cat == "charleston":
            if r["sha256"] != CHARLES or r["frames"] != 1016 or r["fps"] != 50:
                raise ValueError("invalid complete Charleston training target")
            name = "charleston.npz"
        else:
            if cat not in {"walk", "run"} or r["split"] != "train" or r["gates"]["pass"] is not True:
                raise ValueError(f"nontraining row {r}")
            source = raw[r["source"]]
            if (source["source_group"] != r["source_group"] or r["source_group"] in reserved
                    or source["sha256"] != r["source_sha256"] or source["status"] != "accepted"):
                raise ValueError(f"split/lineage mismatch {r}")
            name = cat + "__" + path.name
        if name in names:
            raise ValueError(f"duplicate output {name}")
        names.add(name)
        frames[cat] += r["frames"]
        validated.append((path, name, r))
    if set(frames) != {"walk", "run", "charleston"} or frames["charleston"] != 1016:
        raise ValueError(f"missing required modes: {frames}")
    out.mkdir(mode=0o700)
    for path, name, _ in validated:
        shutil.copyfile(path, out / name)
    summary = {"from_manifest_sha256": sha(manifest_path), "umr_sha": PIN, "frames_by_mode": dict(frames),
               "holdout": manifest["holdout"], "targets": manifest["targets"],
               "train": [dict(r, staged_filename=name) for _, name, r in validated]}
    (out / "stage-manifest.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    s = stage(a.manifest, a.out)
    print(json.dumps({"frames": s["frames_by_mode"], "clips": len(s["train"])}))
