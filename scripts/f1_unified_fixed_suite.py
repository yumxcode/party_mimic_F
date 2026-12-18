"""Run frozen fixed-reference regressions and current data representatives, on CPU.

Use the D2 Python environment and PYTHONPATH=D2/pm/src; --onnx must be the same
single external-goal tracker graph for every row. Before replay, preflight.json
records the original inputs and their frame-zero hard-ankle status; it does not
filter rows or affect summary.json. Use --preflight-only for the input report
with NumPy but no policy or simulator (exit 1 if any input is missing, invalid, or
outside the frame-zero limits, or the suite is incomplete).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from zipfile import BadZipFile

REPO = Path(__file__).resolve().parents[1]
SUITE_ROWS = 26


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


def input_preflight(suite):
    # Match the replay loader and the hard tendons in its pinned XML, not the
    # tighter reference-preparation diamond or the optional PD target projection.
    if __package__ in (None, "") and str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tools import f1_unified_stack as stack

    if stack.sha256(stack.XML) != stack.XML_SHA:
        raise ValueError("D2 hard-ankle XML digest mismatch")
    names, *_ = stack.tables()
    tendons = {}
    for fixed in ET.parse(stack.XML).findall("./tendon/fixed"):
        tendons[fixed.attrib["name"]] = (
            [names.index(j.attrib["joint"]) for j in fixed.findall("joint")],
            [float(j.attrib["coef"]) for j in fixed.findall("joint")],
            *map(float, fixed.attrib["range"].split()),
        )

    rows = []
    for name, skill, held, ref in suite:
        row = {"id": name, "mode": skill, "held_out": held, "reference": str(ref),
               "reference_sha256": None, "frame0": None}
        rows.append(row)
        try:
            if not ref.is_file():
                row.update(classification="missing_reference", error="missing reference")
                continue
            row["reference_sha256"] = stack.sha256(ref)
            reference, _ = stack.load_reference(ref)
        except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile, RuntimeError,
                FloatingPointError) as exc:
            row.update(classification="invalid_reference", error=f"{type(exc).__name__}: {exc}")
            continue
        # MuJoCo stores qpos as doubles; replay assigns the loader's float32 pose.
        q = reference["q"][0].astype(float)
        values = {t: float((q[idx] * coef).sum()) for t, (idx, coef, _, _) in tendons.items()}
        margins = {t: min(values[t] - lo, hi - values[t]) for t, (_, _, lo, hi) in tendons.items()}
        minimum = min(margins.values())
        row["frame0"] = dict(value_by_tendon_rad=values, margin_by_tendon_rad=margins, min_margin_rad=minimum)
        row["classification"] = "initial_hard_limit_conflict" if minimum < 0 else "initial_hard_limit_clear"
    return dict(expected_rows=SUITE_ROWS, classification_counts=dict(Counter(r["classification"] for r in rows)),
                rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ("prepared", "out", "onnx", "ckpt"):
        parser.add_argument("--" + p, type=Path, required=p in ("prepared", "out"))
    parser.add_argument("--preflight-only", action="store_true", help="report input diagnostics without running replay or gates")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--project-ankle-target", action="store_true", help="use matching experimental train-time projection")
    policy.add_argument("--ground-height-phase", action="store_true", help="use the fixed-only H10 experimental graph")
    args = parser.parse_args(argv)
    if not args.preflight_only and (args.onnx is None or args.ckpt is None):
        parser.error("--onnx and --ckpt are required unless using --preflight-only")
    args.out.mkdir(parents=True, exist_ok=False)
    suite = [*official(args.prepared), *representatives(args.prepared)]
    preflight = input_preflight(suite)
    (args.out / "preflight.json").write_text(json.dumps(preflight, indent=2, allow_nan=False) + "\n")
    if args.preflight_only:
        clear_rows = preflight["classification_counts"].get("initial_hard_limit_clear", 0)
        return 0 if clear_rows == len(suite) == SUITE_ROWS else 1

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="disable", OMP_NUM_THREADS="1")
    env.pop("PYOPENGL_PLATFORM", None)
    summary = []
    for name, skill, held, ref in suite:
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
                if args.ground_height_phase:
                    cmd.append("--ground-height-phase")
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
                                                           "pass": len(summary) == SUITE_ROWS and all(r["pass"] for r in summary)},
                                                          indent=2, allow_nan=False) + "\n")
    return 0 if len(summary) == SUITE_ROWS and all(r["pass"] for r in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
