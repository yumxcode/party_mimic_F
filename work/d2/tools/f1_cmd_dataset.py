#!/usr/bin/env python3
"""Training set of the conditional locomotion generator (LocoGen): per-frame labels from the gated walk / run
libraries (PartyMimic npz, 50 Hz).

Per frame:
  q (29)            joint targets, F1_JOINT_NAMES order
  z, roll, pitch    root height and the pelvis tilt relative to its own yaw frame (yaw itself is integrated
                    from the yaw-rate command by the generator, so it is not a target)
  v (3)             instantaneous root velocity in the yaw frame (vx, vy, wz)  -- auxiliary target
  cmd (3)           command label: the same velocity smoothed over a centred 1 s window (the "intended" speed)
  contact (2)       left / right foot contact (PartyMimic set_ref_contact口径: ankle height below the clip's
                    own floor quantile + 3 cm and horizontal foot speed < 0.5 m/s, runs >= 3 frames)
  phase (1)         gait phase: left-foot contact onset = 0, right-foot onset = 0.5, linear in between
  step_hz (1)       steps per second of the cycle around the frame
  mode              0 walk, 1 run, 2 stand (speed < 0.15 m/s and |wz| < 0.25 rad/s: no gait, phase meaningless)

--mirror doubles the set with the left/right mirrored motion (swapped sides, roll / yaw joints negated,
vy and wz negated) so side-stepping to the left and right are equally represented; the mirror is checked
with FK (feet y -> -y).

Usage: python tools/f1_cmd_dataset.py --libs walk=data/motions/f1_walk,data/motions/f1_walk_cmd \
           run=data/motions/f1_run_e1g,data/motions/f1_run_cmd --out work/locogen/dataset.npz --mirror
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from f1_ref_stream import RefStream, quat_to_mat, yaw_mat  # noqa: E402
from f1_torch_fk import FEET, TorchFK, f1_joint_names  # noqa: E402

DT = 0.02
MODES = ("walk", "run", "stand")
# joints whose angle flips under a left/right mirror (y -> -y). Derived from the MJCF, not from the names: a joint
# flips iff its right-side world axis (neutral pose) equals M @ (left axis) with M = diag(1,-1,1), and keeps its sign
# iff it equals -M @ (left axis). The arms' body frames are rotated, so shoulder_roll keeps while shoulder_yaw /
# elbow_yaw / wrist_pitch / wrist_roll flip (tools/f1_cmd_dataset.py --mirror checks every body with FK).
MIRROR_FLIP = ("hip_roll_joint", "hip_yaw_joint", "ankle_roll_joint", "shoulder_yaw_joint", "elbow_yaw_joint",
               "wrist_pitch_joint", "wrist_roll_joint", "lumbar_roll_joint", "lumbar_yaw_joint")


def smooth(x, win):
    """centred moving average (edge-padded)"""
    if win <= 1:
        return x
    k = np.ones(win, np.float64) / win
    pad = win // 2
    xp = np.concatenate((np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], win - 1 - pad, 0)))
    return np.stack([np.convolve(xp[:, i], k, mode="valid") for i in range(x.shape[1])], 1)


def runs(mask, min_len):
    """boolean mask -> list of (start, end) of True runs with length >= min_len"""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        out.append((start, len(mask)))
    return out


def onsets(runs_):
    return [a for a, _ in runs_]


def gait_phase(contact, T):
    """phase per frame from alternating foot-contact onsets (left 0.0, right 0.5); frames outside the first /
    last full cycle are extrapolated with the neighbouring cycle length. Returns phase, step_hz, valid."""
    ev_L = onsets(runs(contact[:, 0], 3))
    ev_R = onsets(runs(contact[:, 1], 3))
    events = sorted([(t, 0.0) for t in ev_L] + [(t, 0.5) for t in ev_R])
    # keep strictly alternating foot: drop an event of the same foot as the previous one
    alt = []
    for t, p in events:
        if alt and (p == alt[-1][1] or t <= alt[-1][0]):
            continue
        alt.append((t, p))
    phase = np.full(T, np.nan)
    step_hz = np.full(T, np.nan)
    if len(alt) < 2:
        return phase, step_hz, False
    ts = np.array([t for t, _ in alt], float)
    ps = np.array([p for _, p in alt])
    for i in range(len(alt) - 1):
        a, b = alt[i][0], alt[i + 1][0]
        seg = np.arange(a, b)
        phase[seg] = (alt[i][1] + (seg - a) / (b - a) * 0.5) % 1.0
        step_hz[seg] = 1.0 / ((b - a) * DT)  # steps per second: one step per half cycle
    # extrapolate the head and tail with the first / last half-cycle length
    h = alt[1][0] - alt[0][0]
    head = np.arange(0, alt[0][0])
    phase[head] = (alt[0][1] - (alt[0][0] - head) / h * 0.5) % 1.0
    step_hz[head] = 1.0 / (h * DT)
    t_ = alt[-1][0]
    h = alt[-1][0] - alt[-2][0]
    tail = np.arange(t_, T)
    phase[tail] = (alt[-1][1] + (tail - t_) / h * 0.5) % 1.0
    step_hz[tail] = 1.0 / (h * DT)
    return phase, step_hz, True


def tilt_roll_pitch(R):
    """pelvis tilt relative to its yaw frame: R_tilt = yaw_mat(R)^T R -> roll (x) / pitch (y) Euler ZYX."""
    Rt = np.einsum("bji,bjk->bik", yaw_mat(R), R)  # H^T R
    roll = np.arctan2(Rt[:, 2, 1], Rt[:, 2, 2])
    pitch = np.arctan2(-Rt[:, 2, 0], np.hypot(Rt[:, 2, 1], Rt[:, 2, 2]))
    return roll, pitch


def mirror_joints(q, names):
    out = q.copy()
    for i, n in enumerate(names):
        k = i
        if n.startswith("left_"):
            k = names.index("right_" + n[len("left_"):])
        elif n.startswith("right_"):
            k = names.index("left_" + n[len("right_"):])
        out[:, k] = -q[:, i] if n.endswith(MIRROR_FLIP) else q[:, i]
    return out


def process_clip(path: Path, cat: str, fk: TorchFK, win_smooth: int, stand_pitch_max: float = 0.0, zero_stand_cmd: bool = False):
    """stand_pitch_max (deg): standing frames with a larger |pitch| / |roll| (bows, bends in the HDM / CMU trials)
    are dropped -- they are not locomotion and pull the stand regression into a 35 deg crouch (v1e stop);
    zero_stand_cmd: the command label of standing frames is set to 0 so the idle pose does not vary with wz."""
    s = RefStream.from_motion_file(str(path))
    p, quat, q = s.root_p.astype(np.float64), s.root_quat.astype(np.float64), s.q.astype(np.float64)
    T = len(q)
    R = s.d["root_R"].astype(np.float64)
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s_ = np.cos(yaw), np.sin(yaw)
    v_world = s.d["root_v"].astype(np.float64)
    vx = c * v_world[:, 0] + s_ * v_world[:, 1]
    vy = -s_ * v_world[:, 0] + c * v_world[:, 1]
    wz = np.gradient(np.unwrap(yaw), DT)
    v = np.stack((vx, vy, wz), 1)
    cmd = smooth(v, win_smooth)
    feet_root = fk.positions(torch.tensor(R, dtype=torch.float32), torch.tensor(q, dtype=torch.float32), FEET).numpy()
    feet = p[:, None, :] + feet_root  # fk.positions already applies the root rotation: + root position = world
    fz, fxy = feet[:, :, 2], feet[:, :, :2]
    floor = np.quantile(fz, 0.05, axis=0)
    fspd = np.linalg.norm(np.gradient(fxy, axis=0), axis=2) / DT
    contact = (fz < floor[None] + 0.03) & (fspd < 0.5)
    for side in range(2):
        keep = np.zeros(T, bool)
        for a, b in runs(contact[:, side], 3):
            keep[a:b] = True
        contact[:, side] = keep
    phase, step_hz, ok = gait_phase(contact, T)
    roll, pitch = tilt_roll_pitch(R)
    speed = np.hypot(cmd[:, 0], cmd[:, 1])
    mode = np.full(T, 1 if cat == "run" else 0, np.int64)
    stand = (speed < 0.15) & (np.abs(cmd[:, 2]) < 0.25)
    mode[stand] = 2
    if not ok:  # no alternating foot contacts: no gait (standing / pivoting): phase and cadence are undefined -> 0
        phase[:] = 0.0
        step_hz[:] = 0.0
    phase[stand] = 0.0
    if zero_stand_cmd:
        cmd[stand] = 0.0
    keep = np.ones(T, bool)
    if stand_pitch_max > 0:
        keep[stand & ((np.abs(pitch) > np.radians(stand_pitch_max)) | (np.abs(roll) > np.radians(stand_pitch_max)))] = False
    return dict(q=q, z=p[:, 2].copy(), roll=roll, pitch=pitch, v=v, cmd=cmd, contact=contact.astype(np.float32),
                phase=phase, step_hz=step_hz, mode=mode, root_p=p, root_quat=quat, feet=feet, R=R, yaw=yaw, keep=keep,
                frame=np.arange(T))  # original frame index: pairs are formed only across consecutive kept frames


def mirror_clip(d, names):
    out = dict(d)
    out["q"] = mirror_joints(d["q"], names)
    out["root_p"] = d["root_p"] * np.array([1, -1, 1])
    # mirror the root rotation: y -> -y (x, z kept) => yaw and roll negated
    out["yaw"] = -d["yaw"]
    out["roll"], out["pitch"] = -d["roll"], d["pitch"]
    out["v"] = d["v"] * np.array([1, -1, -1])
    out["cmd"] = d["cmd"] * np.array([1, -1, -1])
    out["contact"] = d["contact"][:, ::-1].copy()
    out["feet"] = d["feet"][:, ::-1] * np.array([1, -1, 1])
    # the mirrored left foot is the original right foot: shift the phase so that 0 is again a left-foot onset
    out["phase"] = np.where(d["mode"] == 2, d["phase"], (d["phase"] + 0.5) % 1.0)
    R = d["R"].copy()
    F = np.diag([1.0, -1.0, 1.0])
    out["R"] = np.einsum("ij,bjk,lk->bil", F, R, F)
    out["root_quat"] = None
    return out


def quat_from_R(R):
    from f1_ref_stream import mat_to_quat

    return np.array([mat_to_quat(r) for r in R])


def check_mirror(fk, names, d):
    """FK of the mirrored pose must give feet mirrored (y -> -y) in the mirrored root frame."""
    dm = mirror_clip(d, names)
    f0 = fk.positions(torch.tensor(d["R"], dtype=torch.float32), torch.tensor(d["q"], dtype=torch.float32), FEET).numpy()
    fm = fk.positions(torch.tensor(dm["R"], dtype=torch.float32), torch.tensor(dm["q"], dtype=torch.float32), FEET).numpy()
    # the mirrored variant's foot 0 is the mirrored original right foot
    return float(np.abs(fm - f0[:, ::-1] * np.array([1, -1, 1])).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libs", nargs="+", required=True, help="cat=dir[,dir...]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--win_smooth", type=int, default=50)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--min_frames", type=int, default=50)
    ap.add_argument("--stand_pitch_max", type=float, default=0.0, help="deg; standing frames beyond this |pitch|/|roll| are dropped (v3: 15)")
    ap.add_argument("--zero_stand_cmd", action="store_true", help="standing frames get command label 0 (v3)")
    a = ap.parse_args()
    names = f1_joint_names()
    fk = TorchFK()
    cols = {k: [] for k in ("q", "z", "roll", "pitch", "v", "cmd", "contact", "phase", "step_hz", "mode", "root_p", "root_quat", "feet")}
    clip_ids, frames, clips = [], [], []
    mirror_err = 0.0
    for spec in a.libs:
        cat, dirs = spec.split("=", 1)
        assert cat in ("walk", "run"), cat
        for dd in dirs.split(","):
            for p in sorted(Path(dd).glob("*.npz")):
                d = process_clip(p, cat, fk, a.win_smooth, a.stand_pitch_max, a.zero_stand_cmd)
                variants = [d]
                if a.mirror:
                    dm = mirror_clip(d, names)
                    dm["root_quat"] = quat_from_R(dm["R"])
                    variants.append(dm)
                    mirror_err = max(mirror_err, check_mirror(fk, names, d))
                n_all = len(d["q"])
                for vi, v_ in enumerate(variants):
                    if a.stand_pitch_max > 0 and not v_["keep"].all():  # the mirror keeps the same frames
                        k_ = v_["keep"]
                        v_ = {kk: (vv[k_] if isinstance(vv, np.ndarray) and vv.shape[:1] == (n_all,) else vv) for kk, vv in v_.items()}
                    n = len(v_["q"])
                    if n < a.min_frames:
                        continue
                    for k in cols:
                        cols[k].append(v_[k])
                    clip_ids.append(np.full(n, len(clips), np.int64))
                    frames.append(v_["frame"] if "frame" in v_ else np.arange(n))
                    clips.append({"path": str(p), "cat": cat, "mirror": vi == 1, "frames": n,
                                  "v_mean": float(np.hypot(v_["cmd"][:, 0], v_["cmd"][:, 1]).mean()),
                                  "frac_stand": float((v_["mode"] == 2).mean()), "gait_ok": bool(np.isfinite(v_["step_hz"]).mean() > 0.5)})
                print(f"[{cat}] {p.name}: {n} frames v={d['cmd'][:, 0].mean():+.2f} stand={float((d['mode'] == 2).mean()):.2f} gait={bool(np.isfinite(d['step_hz']).mean() > 0.5)}", flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out.update(clip=np.concatenate(clip_ids), frame=np.concatenate(frames))
    sp = np.hypot(out["cmd"][:, 0], out["cmd"][:, 1])
    out["mode"] = out["mode"].astype(np.int64)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    meta = {"clips": clips, "n_frames": int(len(out["q"])), "modes": MODES, "mirror": a.mirror, "mirror_fk_err_m": mirror_err,
            "win_smooth": a.win_smooth, "libs": a.libs}
    # cadence look-up for the generator: median steps/s per mode and 0.1 m/s speed bin (stand -> 0)
    cadence = {}
    for i, m in enumerate(MODES):
        sel = out["mode"] == i
        tab = []
        for lo in np.arange(0, 3.05, 0.1):
            s_ = sel & (sp >= lo) & (sp < lo + 0.1)
            tab.append(round(float(np.median(out["step_hz"][s_])), 3) if s_.sum() >= 50 and m != "stand" else 0.0)
        cadence[m] = tab
    meta["cadence_table"] = {"speed_bin_m_s": 0.1, "table": cadence}
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    summ = {m: int((out["mode"] == i).sum()) for i, m in enumerate(MODES)}
    print(json.dumps({"frames": meta["n_frames"], "clips": len(clips), "mode_frames": summ, "mirror_fk_err_m": mirror_err}))


if __name__ == "__main__":
    main()
