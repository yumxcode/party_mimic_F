#!/usr/bin/env python3
"""Inventory of the UMR F1 reference set (data/umr_f1, qpos (T, 36) at the clip's own fps).

Per clip: frames, fps, duration, and after resampling to 50 Hz the root velocity in the pelvis heading frame
(vx forward, vy left, wz yaw rate) from central differences of the root position / yaw. Per directory: total
seconds and the fraction of 50 Hz frames in the speed / direction bands used by the velocity-command generator
(stand < 0.15 m/s, slow 0.15-0.8, walk 0.8-1.6, run 1.6-2.4, > 2.4; lateral |vy| > 0.2 m/s, backward vx < -0.2,
turn |wz| > 0.3 rad/s). Nothing is gated here: this is the raw coverage before the retarget gates.

Usage: python tools/f1_umr_inventory.py --root data/umr_f1 --out docs/umr_f1_inventory.json [--md docs/umr_f1_inventory.md]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

DT = 0.02


def quat_to_mat(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return R


def yaw_of(R):
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def resample(x, src_fps, n):
    """PartyMimic MotionLib resampling (linear in position / joints; quaternion slerp handled by the caller)."""
    T = x.shape[0]
    t = np.arange(n, dtype=np.float32) * DT * src_fps
    i0 = np.clip(np.floor(t).astype(int), 0, T - 2)
    a = np.clip(t - i0, 0, 1)[:, None]
    return x[i0] * (1 - a) + x[i0 + 1] * a


def slerp(q0, q1, a):
    q1 = q1.copy()
    flip = np.sum(q0 * q1, axis=-1) < 0
    q1[flip] *= -1
    d = np.clip(np.sum(q0 * q1, axis=-1), -1, 1)
    th = np.arccos(d)
    s = np.sin(th)
    out = np.where((s < 1e-6)[:, None], q0, (np.sin((1 - a) * th)[:, None] * q0 + np.sin(a * th)[:, None] * q1) / np.maximum(s, 1e-6)[:, None])
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def gradient(x, dt):
    g = np.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def clip_stats(path: Path):
    d = np.load(path, allow_pickle=True)
    qpos = d["qpos"].astype(np.float64)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    T = qpos.shape[0]
    dur = (T - 1) / fps
    n = int(np.floor(dur / DT)) + 1
    p = resample(qpos[:, :3], fps, n)
    t = np.arange(n, dtype=np.float32) * DT * fps
    i0 = np.clip(np.floor(t).astype(int), 0, T - 2)
    a = np.clip(t - i0, 0, 1).astype(np.float64)
    q = slerp(qpos[i0, 3:7], qpos[i0 + 1, 3:7], a)
    R = quat_to_mat(q)
    v = gradient(p, DT)
    yaw = yaw_of(R)
    wz = gradient(np.unwrap(yaw), DT)
    c, s = np.cos(yaw), np.sin(yaw)
    vx = c * v[:, 0] + s * v[:, 1]
    vy = -s * v[:, 0] + c * v[:, 1]
    sp = np.hypot(vx, vy)
    ground_z = float(np.asarray(d["ground_z"]).reshape(-1)[0]) if "ground_z" in d.files else None
    return {
        "file": path.name, "dir": path.parent.name, "frames_src": int(T), "fps": fps, "seconds": round(dur, 2),
        "frames_50hz": int(n), "root_z_mean": float(p[:, 2].mean()), "ground_z": ground_z,
        "speed_mean": float(sp.mean()), "speed_p10": float(np.percentile(sp, 10)), "speed_p90": float(np.percentile(sp, 90)),
        "vx_mean": float(vx.mean()), "vy_mean": float(vy.mean()), "wz_mean": float(wz.mean()),
        "abs_wz_p90": float(np.percentile(np.abs(wz), 90)),
        "frac_stand": float((sp < 0.15).mean()), "frac_slow": float(((sp >= 0.15) & (sp < 0.8)).mean()),
        "frac_walk": float(((sp >= 0.8) & (sp < 1.6)).mean()), "frac_run": float(((sp >= 1.6) & (sp < 2.4)).mean()),
        "frac_fast": float((sp >= 2.4).mean()), "frac_lateral": float((np.abs(vy) > 0.2).mean()),
        "frac_backward": float((vx < -0.2).mean()), "frac_turn": float((np.abs(wz) > 0.3).mean()),
    }


BANDS = ("frac_stand", "frac_slow", "frac_walk", "frac_run", "frac_fast", "frac_lateral", "frac_backward", "frac_turn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/umr_f1")
    ap.add_argument("--out", default="docs/umr_f1_inventory.json")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    clips = [clip_stats(p) for p in sorted(root.rglob("*.npz"))]
    dirs: dict[str, dict] = {}
    for c in clips:
        dd = dirs.setdefault(c["dir"], {"clips": 0, "seconds": 0.0, "frames_50hz": 0, **{b: 0.0 for b in BANDS}})
        dd["clips"] += 1
        dd["seconds"] += c["seconds"]
        for b in BANDS:
            dd[b] += c[b] * c["frames_50hz"]
        dd["frames_50hz"] += c["frames_50hz"]
    for dd in dirs.values():
        for b in BANDS:
            dd[b] = round(dd[b] / max(dd["frames_50hz"], 1), 4)
        dd["seconds"] = round(dd["seconds"], 1)
    tot = {"clips": len(clips), "seconds": round(sum(c["seconds"] for c in clips), 1),
           "frames_50hz": int(sum(c["frames_50hz"] for c in clips)),
           **{b: round(sum(c[b] * c["frames_50hz"] for c in clips) / max(sum(c["frames_50hz"] for c in clips), 1), 4) for b in BANDS}}
    out = {"root": str(root), "total": tot, "dirs": dirs, "clips": clips}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    if args.md:
        lines = [f"# UMR F1 reference set inventory ({root}, {len(clips)} npz)", "",
                 "Raw coverage before any retarget gate; velocities from the root position / yaw of the retargeted qpos at 50 Hz,",
                 "in the pelvis heading frame. Bands: stand < 0.15 m/s, slow 0.15-0.8, walk 0.8-1.6, run 1.6-2.4, fast >= 2.4;",
                 "lateral |vy| > 0.2 m/s, backward vx < -0.2 m/s, turn |wz| > 0.3 rad/s.", "",
                 f"Total: {tot['clips']} clips, {tot['seconds']} s, {tot['frames_50hz']} frames at 50 Hz.", "",
                 "| dir | clips | s | stand | slow | walk | run | fast | lateral | backward | turn |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, dd in sorted(dirs.items()):
            lines.append(f"| {k} | {dd['clips']} | {dd['seconds']} | " + " | ".join(f"{100 * dd[b]:.0f}%" for b in BANDS) + " |")
        lines.append(f"| **all** | {tot['clips']} | {tot['seconds']} | " + " | ".join(f"{100 * tot[b]:.0f}%" for b in BANDS) + " |")
        Path(args.md).write_text("\n".join(lines) + "\n")
    print(json.dumps({"total": tot}, indent=1))
    for k, dd in sorted(dirs.items()):
        print(f"{k:32s} {dd['clips']:3d} clips {dd['seconds']:8.1f} s  " + " ".join(f"{b[5:]}={100 * dd[b]:.0f}%" for b in BANDS))


if __name__ == "__main__":
    main()
