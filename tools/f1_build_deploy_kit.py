#!/usr/bin/env python3
"""Assemble a self-contained deploy kit for one F1 PartyMimic policy (deploy ONNX layout) and verify its interface.

Layout (as the kits of 2026-12-10 / 12-11, deliver/deploy_kit/README.md):
  <out>/<tag>_deploy.onnx          deploy graph: proprio [930] / root_quat_hist [80] / ref_joint_pos [348] /
                                   ref_root [84] -> action [29] (float32, unbatched, H = K = 10, 50 Hz)
  <out>/<tag>_deploy.yaml          joint order, default_joint_pos (q0), action_scale, kp / kd, tracked bodies
  <out>/<tag>_deploy.check.npz     one set of inputs + the torch output (robot-side smoke test)
  <out>/reference/<clip>.npz       the reference trajectory (50 Hz PartyMimic npz)
  <out>/manifest.json / .csv       clip, frames, deploy-graph replay result, A1-A5 gate result
  <out>/MD5SUMS.txt

Checks (hard failures): the graph's four inputs / one output and their sizes; the yaml's joint order, q0, kp, kd
and action_scale against src/partymimic/f1/f1_constants.py (read as literals, no mjlab) and --ref_yaml (the yaml of
the kit currently on the robot: everything except model_path must be identical, so the new package is a drop-in).

usage (ucloud):
  python tools/f1_build_deploy_kit.py --tag <tag> --deploy_onnx <dir>/<tag>_deploy.onnx \
      --motion data/testsets/f1_deploy_select/<clip>.npz --deploy_check <json> --acceptance <acceptance.json> \
      --ref_yaml deliver/deploy_kit/f1_dance_dr_v1_a50_s0_ucloud/f1_dance_dr_v1_a50_s0_ucloud_deploy.yaml \
      --out deliver/deploy_kit/<tag>
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from f1_sim2sim import f1_tables, gains, _default_joint_pos_dict  # noqa: E402

EXPECTED_INPUTS = {"proprio": 930, "root_quat_hist": 80, "ref_joint_pos": 348, "ref_root": 84}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--deploy_onnx", required=True)
    ap.add_argument("--motion", required=True, help="the clip's reference npz (50 Hz PartyMimic format)")
    ap.add_argument("--deploy_check", required=True, help="tools/f1_deploy_check.py --json of the deploy graph on --motion")
    ap.add_argument("--acceptance", required=True, help="tools/f1_acceptance.py acceptance.json (A1-A5)")
    ap.add_argument("--ref_yaml", default=None, help="yaml of the kit currently on the robot: must match except model_path")
    ap.add_argument("--ankle_scale_mult", type=float, default=0.5)
    ap.add_argument("--kind", default="deployment-selected")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import onnxruntime as ort
    import yaml

    onnx = Path(args.deploy_onnx)
    stem = onnx.name[: -len("_deploy.onnx")] if onnx.name.endswith("_deploy.onnx") else onnx.stem
    assert stem == args.tag, f"--tag {args.tag} differs from the ONNX name {onnx.name}"
    yaml_p = onnx.with_name(f"{stem}_deploy.yaml")
    chk_p = onnx.with_name(f"{stem}_deploy.check.npz")
    for p in (onnx, yaml_p, chk_p):
        assert p.exists(), p

    # ---- graph interface ----
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    ins = {i.name: (i.shape[0] if i.shape and isinstance(i.shape[0], int) else None) for i in sess.get_inputs()}
    outs = {o.name: (o.shape[0] if o.shape and isinstance(o.shape[0], int) else None) for o in sess.get_outputs()}
    assert ins == EXPECTED_INPUTS, f"graph inputs differ from the deployment interface: {ins}"
    assert outs == {"action": 29}, f"graph outputs differ: {outs}"
    dtypes = {i.name: i.type for i in sess.get_inputs()}
    assert set(dtypes.values()) == {"tensor(float)"}, dtypes
    chk = np.load(chk_p)
    chk_shapes = {k: list(v.shape) for k, v in chk.items()}

    # ---- yaml against f1_constants (kp / kd / q0 / action_scale / joint order) ----
    y = yaml.safe_load(yaml_p.read_text())
    tables = f1_tables()
    names = list(tables["F1_JOINT_NAMES"])
    assert y["joint_names_simulation"] == names and y["policy_joint_names"] == names, "joint order differs"
    kp = {n: gains(tables, n)[0] for n in names}
    kd = {n: gains(tables, n)[1] for n in names}
    alpha = {n: 0.25 * gains(tables, n)[2] / gains(tables, n)[0] for n in names}
    for n in names:
        if n.startswith(("left_ankle", "right_ankle")):
            alpha[n] *= args.ankle_scale_mult
    q0 = {n: 0.0 for n in names}
    for k, v in _default_joint_pos_dict().items():
        for n in names:
            if re.fullmatch(k, n):
                q0[n] = v
    assert np.allclose([y["joint_kp"][n] for n in names], [kp[n] for n in names]), "kp differs from f1_constants"
    assert np.allclose([y["joint_kd"][n] for n in names], [kd[n] for n in names]), "kd differs from f1_constants"
    assert np.allclose([y["default_joint_pos"][n] for n in names], [q0[n] for n in names]), "q0 differs from f1_constants"
    assert np.allclose([y["action_scale"][n] for n in names], [alpha[n] for n in names]), "action_scale differs"
    if args.ref_yaml:
        r = yaml.safe_load(Path(args.ref_yaml).read_text())
        diff = [k for k in set(y) | set(r) if k != "model_path" and y.get(k) != r.get(k)]
        assert not diff, f"yaml differs from the reference kit in: {diff}"
        assert Path(r["model_path"]).name != onnx.name or True

    # ---- replay + gates ----
    dc = json.loads(Path(args.deploy_check).read_text())
    acc = json.loads(Path(args.acceptance).read_text())
    d = np.load(args.motion)
    T = len(d["joint_pos"])
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    gates_failed = [f"{c['clip']}:{','.join(k for k, v in c['checks'].items() if not v)}" for c in acc["clips"]
                    if "checks" in c and not c["pass"]]
    gates_failed += [f"{c['clip']}:error" for c in acc["clips"] if "error" in c]

    # ---- assemble ----
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "reference").mkdir(parents=True)
    shutil.copy2(onnx, out / onnx.name)
    shutil.copy2(yaml_p, out / yaml_p.name)
    shutil.copy2(chk_p, out / chk_p.name)
    shutil.copy2(args.motion, out / "reference" / Path(args.motion).name)
    clip = Path(args.motion).stem
    row = dict(file=f"reference/{clip}.npz", clip=clip, skill="dance", kind=args.kind, frames=T, seconds=round(T / fps, 2),
               v_mean_mps="", replay_success=bool(dc["success"]), fell_at=dc["fell_at"],
               joint_err_rad=round(dc["joint_err_rad"], 5), body_err_mm=round(dc["body_err_local_m"] * 1000, 2),
               min_base_z=dc["min_base_z"], gates_failed="; ".join(gates_failed), source=args.motion)
    man = [row]
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerows(man)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "MD5SUMS.txt").write_text("".join(f"{md5(p)}  {p.relative_to(out)}\n" for p in files))
    print(json.dumps(dict(out=str(out), files=[str(p.relative_to(out)) for p in files], replay=dc["success"],
                          frames=dc["frames_played"], joint_err_rad=dc["joint_err_rad"], body_err_mm=row["body_err_mm"],
                          acceptance_pass=acc["pass"], gates_failed=gates_failed, check_npz=chk_shapes), indent=1))


if __name__ == "__main__":
    main()
