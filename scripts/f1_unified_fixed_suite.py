"""Run frozen fixed-reference regressions and current data representatives, on CPU.

Use the D2 Python environment and PYTHONPATH=D2/pm/src; --onnx must be the same
single external-goal tracker graph for every row.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]


def official(root):
    plan = json.loads((REPO / "docs/walk_run_accept_clips.json").read_text())["clips"]
    for c in plan:
        skill, clip, hold = c["skill"], c["clip"], c["kind"] == "held-out"
        # Final walking references, and historical e1b running references (R suite).
        folder = {("walk", True): "f1_walk_holdout_roll_v6", ("walk", False): "f1_walk_accept_roll",
                  ("run", True): "f1_run_holdout_e1b", ("run", False): "f1_run_accept_e1b"}[(skill, hold)]
        yield f"legacy_{clip}", skill, hold, REPO / "data/testsets" / folder / (clip + ".npz")
    for i, clip in enumerate(("dance1_subject3_255_706", "dance2_subject1_352_795", "dance2_subject4_2835_2925",
                              "dance2_subject3_300_450")):
        yield f"legacy_{clip}", "dance", i == 3, REPO / "data/testsets/f1_dance_accept" / (clip + ".npz")
    for name, path in (("ref6", "train/charleston/ref6.npz"), ("m16", "targets/charleston/m16.npz")):
        yield f"charleston_{name}", "charleston", False, root / path


def representatives(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for mode in ("walk", "run"):
        # Distinct source sequences, deterministic before policy evaluation; keep full chosen windows.
        rows = sorted((r for r in manifest["train"] if r["category"] == mode), key=lambda r: (-r["frames"], r["path"]))
        groups = set()
        for r in rows:
            if r["source_group"] not in groups:
                groups.add(r["source_group"])
                yield f"seen_{mode}_{len(groups)}", mode, False, root / r["path"]
            if len(groups) == 4:
                break
        if len(groups) != 4:
            raise ValueError(f"only {len(groups)} distinct training groups for {mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ("onnx", "ckpt", "prepared", "out"):
        parser.add_argument("--" + p, type=Path, required=True)
    parser.add_argument("--project-ankle-target", action="store_true", help="use matching experimental train-time projection")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="disable", OMP_NUM_THREADS="1")
    env.pop("PYOPENGL_PLATFORM", None)
    summary = []
    for name, skill, held, ref in [*official(args.prepared), *representatives(args.prepared)]:
        here = args.out / name
        here.mkdir()
        row = {"id": name, "mode": skill, "held_out": held, "reference": str(ref), "pass": False}
        if ref.is_file():
            sim, trace, score = (here / s for s in ("sim.json", "trace.npz", "gates.json"))
            with (here / "run.log").open("w") as log:
                cmd = [sys.executable, str(REPO / "tools/f1_unified_run.py"), "--onnx", str(args.onnx),
                       "--ckpt", str(args.ckpt), "--ref-npz", str(ref), "--out", str(trace), "--json", str(sim)]
                if args.project_ankle_target:
                    cmd.append("--project-ankle-target")
                row["sim_exit"] = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
                if sim.is_file() and trace.with_name("trace_motion.npz").is_file():
                    cmd = [sys.executable, str(REPO / "tools/f1_unified_fixed_gates.py"), "--skill", skill, "--sim", str(sim),
                           "--motion", str(trace.with_name("trace_motion.npz")), "--reference", str(ref), "--out", str(score)]
                    row["gates_exit"] = subprocess.run(cmd + (["--held-out"] if held else []), stdout=log,
                                                        stderr=subprocess.STDOUT, env=env).returncode
            if score.is_file():
                r = json.loads(score.read_text())
                row.update(gates=r["gates"], sim=r["sim"])
                ankle, parity = r["sim"].get("ankle") or {}, r["sim"].get("parity") or {}
                row["diamond_pass"] = (ankle.get("violating_substeps") == 0
                                       and isinstance(ankle.get("initial_min_margin_rad"), (int, float))
                                       and ankle["initial_min_margin_rad"] >= 0)
                row["pass"] = (row["sim_exit"] == 0 and row["gates_exit"] == 0 and r["pose_gates_pass"] is True
                               and row["diamond_pass"] and parity.get("passed") is True)
        else:
            row["error"] = "missing reference"
        summary.append(row)
        print(name, "PASS" if row["pass"] else "FAIL", flush=True)
        (args.out / "summary.json").write_text(json.dumps({"complete_rows": len(summary), "rows": summary,
                                                           "pass": len(summary) == 26 and all(r["pass"] for r in summary)},
                                                          indent=2, allow_nan=False) + "\n")
    return 0 if len(summary) == 26 and all(r["pass"] for r in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
