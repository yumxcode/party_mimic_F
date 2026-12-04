#!/usr/bin/env python3
"""gradmotion bootstrap: build the LocoGen training set from the repository's gated libraries and train the
conditional locomotion generator (tools/f1_locogen.py) on the GPU.

Steps inside the task container:
  1. environment: a python with CUDA torch, numpy, scipy, mujoco, onnx, onnxruntime. The image's python is tried
     first; otherwise a uv venv is created and torch comes from the Aliyun mirror of the cu128 wheels (the same
     route scripts/f1_train.py uses), the rest from PyPI / the Aliyun PyPI mirror.
  2. dataset: tools/f1_cmd_dataset.py on data/motions/{f1_walk,f1_walk_cmd,f1_run_e1g,f1_run_cmd} (+ mirror)
  3. training: scripts/f1_locogen_train.py (--steps, --batch) -> output/<tag>/locogen.onnx etc.
  4. publish: everything copied to /workspace/output as <tag>_<file>[.pt] (the only directory the platform lists)

Usage:
    gm-run party_mimic_F/scripts/f1_locogen_gm.py --tag locogen_v1 --steps 20000 --batch 4096
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1_train as boot  # noqa: E402

WS, HERE = boot.WS, boot.HERE
TORCH_INDEX = "https://mirrors.aliyun.com/pytorch-wheels/cu128/"
PYPI_MIRROR = "https://mirrors.aliyun.com/pypi/simple/"
NEEDED = ("torch", "numpy", "scipy", "mujoco", "onnx", "onnxruntime")


def probe(python: str) -> tuple[bool, str, list]:
    """(ok, line, missing): the image python often has CUDA torch but not mujoco / onnx; the missing list is
    returned so that a venv inheriting the image's torch only installs what is lacking."""
    code = (
        "import importlib.util, sys\n"
        "miss = [m for m in ['numpy','scipy','mujoco','onnx','onnxruntime'] if importlib.util.find_spec(m) is None]\n"
        "try:\n"
        "    import torch\n"
        "    cuda = torch.cuda.is_available()\n"
        "except Exception:\n"
        "    miss.append('torch'); cuda = False\n"
        "print('MISSING', miss, 'CUDA', cuda, 'PY', sys.version.split()[0], 'EXE', sys.executable, 'PREFIX', sys.prefix)\n"
    )
    try:
        p = subprocess.run([python, "-c", code], capture_output=True, text=True)
    except (OSError, ValueError) as e:
        return False, f"MISSING {list(NEEDED)} CUDA False PY ? ({e.__class__.__name__})", list(NEEDED)
    out = (p.stdout + p.stderr).strip().splitlines()
    line = next((o for o in out if o.startswith("MISSING")), f"MISSING {list(NEEDED)} CUDA False PY ?")
    missing = [m for m in NEEDED if m in line.replace("'", "").replace("[", " ").replace("]", " ").replace(",", " ").split()]
    return p.returncode == 0 and "MISSING [] CUDA True" in line, line, missing


def ensure_env(log):
    """1. the image python as is; 2. a venv with --system-site-packages on top of it (inherits CUDA torch) plus the
    missing modules; 3. a fresh venv with torch from the Aliyun PyPI mirror (official CUDA build with its nvidia
    wheels; the pytorch-wheels cu128 mirror serves a CPU-only 'torch' here: TASK_20261204_179, CUDA False)."""
    base = os.environ.get("LOCOGEN_PY") or "python3"
    ok, line, missing = probe(base)
    log.append(f"probe {base}: {line}")
    if ok or (os.environ.get("LOCOGEN_ALLOW_CPU") and not missing):
        return base, None
    has_torch_cuda = "CUDA True" in line
    env = dict(os.environ, UV_HTTP_TIMEOUT="600")
    if has_torch_cuda:
        # install the missing modules into the image python's own environment: the image python3 is a virtualenv with
        # torch (TASK_20261204_214: 'pip install --user' is refused inside a virtualenv, 'uv pip install --system'
        # by PEP 668); plain pip into that env first, then uv on the same interpreter
        import re

        exe = (re.search(r"EXE (\S+)", line) or [None, base])[1]
        pkgs = [m for m in missing if m != "torch"]
        r = boot.run([exe, "-m", "pip", "install", "-q", *pkgs, "-i", PYPI_MIRROR], cwd=WS, env=env, tail=4, check=False, timeout=1800)
        if r.returncode != 0:
            r = boot.run(["uv", "pip", "install", "--python", exe, *pkgs, "-i", PYPI_MIRROR], cwd=WS, env=env, tail=4, check=False, timeout=1800)
        if r.returncode != 0:
            r = boot.run([exe, "-m", "pip", "install", "--break-system-packages", "-q", *pkgs, "-i", PYPI_MIRROR], cwd=WS, env=env, tail=4, check=False, timeout=1800)
        base = exe
        ok, line, missing = probe(base)
        log.append(f"probe {base} after install: {line}")
        if ok or (os.environ.get("LOCOGEN_ALLOW_CPU") and not missing):
            return base, None
        raise SystemExit(f"environment incomplete after installing {pkgs}: {line}")
    venv = WS / "locogen_venv"
    if not (venv / "bin" / "python").exists():
        boot.run(["uv", "venv", str(venv), "--python", base], cwd=WS, tail=3)
    py = str(venv / "bin" / "python")
    if True:
        boot.run(["uv", "pip", "install", "--python", py, "torch", "-i", PYPI_MIRROR], cwd=WS, env=env, tail=4, timeout=3600)
        boot.run(["uv", "pip", "install", "--python", py, *[m for m in NEEDED if m != "torch"], "-i", PYPI_MIRROR], cwd=WS, env=env, tail=4, timeout=1800)
    ok, line, missing = probe(py)
    log.append(f"probe venv: {line}")
    if not ok and not (os.environ.get("LOCOGEN_ALLOW_CPU") and not missing):
        raise SystemExit(f"environment incomplete: {line}")
    return py, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="locogen_v1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", default="512,512,512")
    ap.add_argument("--w_foot", type=float, default=5.0)
    ap.add_argument("--w_stance", type=float, default=5.0)
    ap.add_argument("--style_dim", type=int, default=0, help="per-clip style embedding dim (v2: 16)")
    ap.add_argument("--libs", default="walk=data/motions/f1_walk,data/motions/f1_walk_cmd run=data/motions/f1_run_e1g,data/motions/f1_run_cmd")
    ap.add_argument("--no_dataset", action="store_true")
    ap.add_argument("--dataset_flags", default="--mirror", help="extra flags of tools/f1_cmd_dataset.py (v3: --mirror --stand_pitch_max 15 --zero_stand_cmd)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    summary = {"tag": a.tag, "boot": boot.BOOT}
    try:
        _main(a, summary)
    finally:
        (WS / "locogen_gm_summary.json").write_text(json.dumps(summary, indent=1))
        print("\n[boot] ===== bootstrap summary =====", flush=True)
        for line in boot.BOOT:
            print(line, flush=True)


def _main(a, summary):
    log = []
    py, _ = ensure_env(log)
    summary["env"] = log
    for line in log:
        boot.blog(line)
    boot.blog(f"python used: {py}")
    out_dir = WS / "output_locogen" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = out_dir / "dataset.npz"
    if not a.no_dataset or not ds.exists():
        boot.run([py, str(HERE / "tools/f1_cmd_dataset.py"), "--libs", *a.libs.split(), "--out", str(ds), *a.dataset_flags.split()], cwd=HERE, tail=3)
    t0 = time.time()
    boot.run([py, str(HERE / "scripts/f1_locogen_train.py"), "--dataset", str(ds), "--out_dir", str(out_dir), "--steps", str(a.steps),
              "--batch", str(a.batch), "--lr", str(a.lr), "--hidden", a.hidden, "--w_foot", str(a.w_foot), "--w_stance", str(a.w_stance),
              "--seed", str(a.seed), "--style_dim", str(a.style_dim)], cwd=HERE, tail=6, timeout=6 * 3600)
    summary["train_seconds"] = round(time.time() - t0, 1)
    out = WS / "output"
    out.mkdir(exist_ok=True)
    for name in ("locogen.onnx", "locogen.json", "locogen_last.pt", "train_log.json"):
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, out / f"{a.tag}_{name}.pt")
            boot.blog(f"published {a.tag}_{name}.pt ({src.stat().st_size / 1e6:.1f} MB)")
    shutil.copy2(out_dir / "dataset.json", out / f"{a.tag}_dataset.json.pt")
    boot.blog("DONE")


if __name__ == "__main__":
    main()
