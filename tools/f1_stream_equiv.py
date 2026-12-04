#!/usr/bin/env python3
"""External-reference interface vs the baked ONNX, frame by frame.

For every baked ONNX of a directory (policy + one reference motion):
  1. goal vectors: the baked ``goal`` buffer vs ``RefStream.goal(f)`` from the motion file the export used;
  2. reference states: baked q / qd / body_p / body_quat / body_v / body_w vs the stream's arrays and FK;
  3. closed loop: tools/f1_sim2sim.py --onnx (baked) vs --onnx_ext (stream ONNX fed by RefStream), same loop,
     same physics -> rollout npz compared per frame (actions, joint positions, root positions).

Usage: python tools/f1_stream_equiv.py --baked_dir eval/f1_all_e6b_s0/ckpt8k --out eval/f1_stream_equiv.json [--rollout]
(the motion file of a clip = first match in --motion_dirs: the e6b training library, then the e6b acceptance / holdout
reference set, then the dance hold-out and the v6 dance library)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from f1_ref_stream import RefStream  # noqa: E402


def find_motion(stem: str, dirs: list[Path]) -> Path | None:
    for d in dirs:
        for p in d.rglob(stem + ".npz"):
            return p
    return None


def compare_features(baked: Path, motion: Path) -> dict:
    m = onnx.load(str(baked))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    s = RefStream.from_motion_file(str(motion))
    n = len(s)
    res = {"baked_frames": int(inits["goal"].shape[0]), "stream_frames": n}
    if n != inits["goal"].shape[0]:
        res["FRAME_COUNT_MISMATCH"] = True
    n = min(n, inits["goal"].shape[0])
    g = np.stack([s.goal(f) for f in range(n)])
    res["goal_max_abs_diff"] = float(np.abs(g - inits["goal"][:n]).max())
    res["q_max_abs_diff"] = float(np.abs(s.q[:n] - inits["q"][:n]).max())
    res["qd_max_abs_diff"] = float(np.abs(s.d["qd"][:n] - inits["qd"][:n]).max())
    res["body_quat_max_abs_diff"] = float(np.abs(s.root_quat[:n] - inits["body_quat"][:n, 0]).max())
    res["body_v_max_abs_diff"] = float(np.abs(s.d["root_v"][:n] - inits["body_v"][:n, 0]).max())
    res["body_w_max_abs_diff"] = float(np.abs(s.d["root_w"][:n] - inits["body_w"][:n, 0]).max())
    return res


def rollout(onnx: str, motion: Path, out: Path, ext: bool) -> dict:
    cmd = [sys.executable, str(REPO / "tools/f1_sim2sim.py"), "--mjcf", str(REPO / "assets/f1/f1_party.xml"),
           "--out", str(out), "--json", str(out.with_suffix(".json"))]
    if ext:
        cmd += ["--onnx_ext", onnx, "--motion_npz", str(motion)]
    else:
        cmd += ["--onnx", onnx]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": r.stderr[-2000:]}
    return json.loads(out.with_suffix(".json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baked_dir", required=True)
    ap.add_argument("--motion_dirs", default="data/motions/f1_all_e6b,data/testsets/f1_all_e6b_refs,data/testsets/f1_holdout,data/motions/f1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rollout", action="store_true")
    ap.add_argument("--only", default="", help="comma list of clip stems")
    ap.add_argument("--export", action="store_true", help="(re)export the stream ONNX of each baked file")
    a = ap.parse_args()
    dirs = [REPO / d for d in a.motion_dirs.split(",")]
    out_dir = Path(a.out).parent / (Path(a.out).stem + "_rollouts")
    out_dir.mkdir(parents=True, exist_ok=True)
    baked = sorted(p for p in Path(a.baked_dir).glob("*.onnx") if not p.name.endswith(".stream.onnx"))
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    report = {"baked_dir": a.baked_dir, "clips": {}, "max_goal_diff": 0.0, "max_rollout_diff": 0.0}
    for b in baked:
        stem = b.stem
        clip = onnx.load(str(b), load_external_data=False).metadata_props
        clip = next(kv.value for kv in clip if kv.key == "motion")
        if only and clip not in only:
            continue
        motion = find_motion(clip, dirs)
        if motion is None:
            report["clips"][clip] = {"error": "motion npz not found"}
            continue
        ext = b.parent / "stream" / (stem + ".stream.onnx")
        if a.export or not ext.exists():
            subprocess.run([sys.executable, str(REPO / "tools/f1_export_stream_onnx.py"), "--baked", str(b)], check=True,
                           capture_output=True, text=True)
        r = compare_features(b, motion)
        report["max_goal_diff"] = max(report["max_goal_diff"], r["goal_max_abs_diff"])
        if a.rollout:
            rb = rollout(str(b), motion, out_dir / f"{clip}_baked.npz", False)
            re_ = rollout(str(ext), motion, out_dir / f"{clip}_stream.npz", True)
            r["rollout_baked"] = {k: rb.get(k) for k in ("success", "frames_played", "joint_err_rad", "body_err_local_m")}
            r["rollout_stream"] = {k: re_.get(k) for k in ("success", "frames_played", "joint_err_rad", "body_err_local_m")}
            if "error" in rb or "error" in re_:
                r["rollout_error"] = (rb.get("error", "") + re_.get("error", ""))[-2000:]
            else:
                db, ds = np.load(out_dir / f"{clip}_baked.npz"), np.load(out_dir / f"{clip}_stream.npz")
                n = min(len(db["q"]), len(ds["q"]))
                r["rollout_max_action_diff"] = float(np.abs(db["actions"][: n - 1] - ds["actions"][: n - 1]).max())
                r["rollout_max_joint_diff_rad"] = float(np.abs(db["q"][:n] - ds["q"][:n]).max())
                r["rollout_max_root_diff_m"] = float(np.abs(db["root_pos"][:n] - ds["root_pos"][:n]).max())
                report["max_rollout_diff"] = max(report["max_rollout_diff"], r["rollout_max_joint_diff_rad"])
        report["clips"][clip] = r
        print(clip, json.dumps({k: v for k, v in r.items() if not isinstance(v, dict)}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "clips"}))


if __name__ == "__main__":
    main()
