#!/usr/bin/env python3
"""Replay recorded raw inputs through CPU ONNX and the trusted D2 checkpoint actor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import f1_unified_stack as S

ATOL = RTOL = 1e-4


def history_length(sess):
    obs = next((n for n in sess.get_inputs() if n.name == "obs_history"), None)
    if obs is None or len(obs.shape) != 3:
        raise ValueError("invalid ONNX ABI: expected rank-3 obs_history")
    return S.history_length(obs.shape[1])


def session(path, legacy=False):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    if legacy:
        inputs = {"proprio": [S.H * (S.O - 6)], "root_quat_hist": [S.H * 8],
                  "ref_joint_pos": [(S.K + 2) * S.J], "ref_root": [(S.K + 2) * 7]}
        outputs = {"action": [S.J]}
    else:
        history = history_length(sess)
        inputs = {"obs_history": [1, history, S.O], "goal": [1, S.G]}
        outputs = {"actions": [1, S.J]}
    for nodes, expected in ((sess.get_inputs(), inputs), (sess.get_outputs(), outputs)):
        if ({n.name: n.shape for n in nodes} != expected or any(n.type != "tensor(float)" for n in nodes)):
            raise ValueError(f"invalid ONNX ABI: expected float32 {expected}, got "
                             f"{[(n.name, n.shape, n.type) for n in nodes]}")
    if not legacy:
        meta = sess.get_modelmeta().custom_metadata_map
        for key, value in S.metadata(history).items():
            if meta.get(key) != value:
                raise ValueError(f"ONNX metadata mismatch: {key}")
    return sess


def torch_policy(ckpt, *, expected_history=None):
    import torch
    from f1_unified_export import load_actor

    torch.set_num_threads(1)
    actor, _ = load_actor(ckpt, expected_history=expected_history)

    @torch.inference_mode()
    def query(obs, goal):
        return actor(torch.from_numpy(obs), torch.from_numpy(goal)).numpy()

    return query


def onnx_policy(sess):
    def query(obs, goal):
        return sess.run(["actions"], {"obs_history": obs, "goal": goal})[0]

    return query


def action(a, label):
    a = np.asarray(a)
    if a.shape != (1, S.J) or a.dtype != np.float32:
        raise ValueError(f"{label} expected float32 action (1,{S.J}), got {a.shape} {a.dtype}")
    S.finite(label, a)
    return a[0].copy()


def compare(deploy, train):
    deploy, train = np.asarray(deploy), np.asarray(train)
    if deploy.shape != train.shape or train.ndim != 2 or train.shape[-1] != S.J or not len(train):
        raise ValueError("expected aligned action arrays (N,29), N >= 1")
    S.finite("parity actions", deploy, train)
    diff = np.abs(deploy.astype(float) - train.astype(float))
    bad = np.argwhere(diff > ATOL + RTOL * np.abs(train))
    return dict(passed=not bool(len(bad)), frames=len(train), atol=ATOL, rtol=RTOL,
                max_abs=float(diff.max()), mean_abs=float(diff.mean()), mismatches=len(bad),
                first_frame_joint=bad[0].tolist() if len(bad) else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("onnx", "ckpt", "trace"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    result = {"passed": False}
    try:
        sess = session(args.onnx)
        history = history_length(sess)
        deploy = onnx_policy(sess)
        with np.load(args.trace, allow_pickle=False) as trace:
            obs, goal, frames = (trace[k] for k in ("obs_history", "goal", "frames"))
            n = len(frames)
            if (not n or not np.array_equal(frames, np.arange(n)) or obs.shape != (n, history, S.O)
                    or goal.shape != (n, S.G) or obs.dtype != np.float32 or goal.dtype != np.float32
                    or n != int(trace["frames_total"].item())):
                raise ValueError(f"trace must contain all frames and float32 raw actor inputs for H={history}")
        S.finite("parity inputs", obs, goal)
        train = torch_policy(args.ckpt, expected_history=history)
        a, b = [], []
        for f in range(n):
            o, g = obs[f:f+1], goal[f:f+1]
            a.append(action(deploy(o, g), f"ONNX frame {f}"))
            b.append(action(train(o, g), f"torch frame {f}"))
        result = compare(a, b)
    except Exception as exc:
        result.update(error=dict(type=type(exc).__name__, message=str(exc)))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
