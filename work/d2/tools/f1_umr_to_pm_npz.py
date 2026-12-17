#!/usr/bin/env python3
"""Convert a UMR F1 retargeted npz (qpos T×36, URDF joint order) to a PartyMimic motion npz.

Input (Lee-Weather/UMR umr_data/F1/*.npz):
    qpos      [T, 36]  root pos xyz, root quat wxyz, 29 joints in URDF order
                       (lumbar -> arms -> legs; robot_joint_names records the order)
    fps       scalar (30 / 50 / 60 / 90 / 120)
    source_format, source_data, source_sequence_key, smpl_scale, ground_z ...
Output (PartyMimic README "Motion format", same as tools/f1_csv_to_pm_npz.py):
    fps 50, joint_pos [T,29] in the F1_29DOF MJCF order (legs -> lumbar -> arms),
    body_pos_w/body_quat_w [T,1,3/4] pelvis (wxyz) from FK with the project asset.

Steps: slice (--start/--end, source frames) -> resample (linear + slerp) -> optional root-only
lift (same as tools/f1_build_library.py: Gaussian bump so the lowest sole corner reaches
--target_depth, joints untouched) -> permute by joint name -> FK pelvis -> save.
Also records speed statistics of the root (horizontal, from the 50 Hz root positions).

Asset consistency (docs/walk_run_data.md): the UMR F1.5 MJCF and the project F1_29DOF asset have
identical joint names / axes / ranges / zero pose; the leg kinematics are identical to the mm
(hip/knee/ankle FK), the lumbar+arm chain sits 8.6 cm lower in F1.5 (does not affect joint angles).

Usage:
    python tools/f1_umr_to_pm_npz.py --npz data/umr_f1/accad_running/C3_Run_f1.npz \
        --out work/umr_pm/accad_running/C3_Run_f1.npz [--lift] [--start 0 --end 300]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

REPO = Path(__file__).resolve().parent.parent
MJCF = REPO / "assets/f1/f1_party.xml"
URDF_ORDER = [
    "lumbar_yaw_joint", "lumbar_roll_joint", "lumbar_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_pitch_joint", "left_elbow_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_pitch_joint", "right_elbow_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
CORNERS = {"left": (-0.0967, 0.1071, -0.0395, 0.0365), "right": (-0.0967, 0.1071, -0.0365, 0.0395)}
SOLE_Z = -0.0337
SPHERE_R = 0.002


class Fk:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(MJCF))
        self.d = mujoco.MjData(self.m)
        self.mj_order = [self.m.joint(i).name for i in range(1, self.m.njnt)]
        assert set(self.mj_order) == set(URDF_ORDER)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in self.mj_order])
        self.bid = {s: self.m.body(f"{s}_ankle_roll").id for s in CORNERS}
        self.bid0 = self.m.body("base_link").id

    def forward(self, pos, quat_wxyz, j_mj):
        d, m = self.d, self.m
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = pos
        d.qpos[3:7] = quat_wxyz
        d.qpos[self.qadr] = j_mj
        mujoco.mj_forward(m, d)
        return d

    def sole_min(self, pos, quat_wxyz, j_mj):
        d = self.forward(pos, quat_wxyz, j_mj)
        z = np.inf
        for s, (x0, x1, y0, y1) in CORNERS.items():
            Rm = d.xmat[self.bid[s]].reshape(3, 3)
            for x in (x0, x1):
                for y in (y0, y1):
                    z = min(z, (d.xpos[self.bid[s]] + Rm @ np.array([x, y, SOLE_Z]))[2] - SPHERE_R)
        return z


def resample(pos, quat_wxyz, j, in_fps, out_fps):
    T = len(j)
    duration = (T - 1) / in_fps
    times = np.arange(0, duration, 1.0 / out_fps)
    phase = times / duration
    i0 = np.floor(phase * (T - 1)).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    a = phase * (T - 1) - i0
    p = pos[i0] * (1 - a[:, None]) + pos[i1] * a[:, None]
    jj = j[i0] * (1 - a[:, None]) + j[i1] * a[:, None]
    ra = R.from_quat(quat_wxyz[i0][:, [1, 2, 3, 0]])
    rb = R.from_quat(quat_wxyz[i1][:, [1, 2, 3, 0]])
    q_wxyz = np.array([(ra[k] * (rb[k] * ra[k].inv()) ** float(a[k])).as_quat()[[3, 0, 1, 2]]
                       for k in range(len(times))])
    return p, q_wxyz, jj, duration


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--out_fps", type=float, default=50.0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--lift", action="store_true", help="root-only lift so the lowest sole reaches --target_depth")
    ap.add_argument("--target_depth", type=float, default=-0.013)
    ap.add_argument("--name", type=str, default=None, help="clip name recorded in the meta (default: file stem)")
    args = ap.parse_args()

    src = np.load(args.npz, allow_pickle=True)
    names = [str(x) for x in src["robot_joint_names"]]
    assert names == URDF_ORDER, "UMR joint order differs from the expected URDF order"
    fps_in = float(np.asarray(src["fps"]).reshape(-1)[0])
    qpos = np.asarray(src["qpos"], dtype=np.float64)
    a, b = int(args.start), int(len(qpos) if args.end < 0 else args.end)
    qpos = qpos[a:b]
    assert qpos.shape[1] == 36, qpos.shape
    pos = qpos[:, 0:3].copy()
    quat_wxyz = qpos[:, 3:7].copy()
    quat_wxyz /= np.linalg.norm(quat_wxyz, axis=1, keepdims=True)
    j_urdf = qpos[:, 7:36]

    fk = Fk()
    perm = [URDF_ORDER.index(n) for n in fk.mj_order]
    j_mj = j_urdf[:, perm]
    p, q, j, duration = resample(pos, quat_wxyz, j_mj, fps_in, args.out_fps)
    T = len(j)

    zs0 = np.array([fk.sole_min(p[t], q[t], j[t]) for t in range(T)])
    lift_report = None
    if args.lift:
        zs = zs0.copy()
        total = np.zeros(T)
        for _ in range(8):
            need = np.maximum(0.0, -(zs - args.target_depth))
            if need.max() <= 0:
                break
            bump = gaussian_filter1d(need, 3.0, mode="nearest")
            total += bump
            p[:, 2] += bump
            zs = np.array([fk.sole_min(p[t], q[t], j[t]) for t in range(T)])
        res = np.maximum(0.0, -(zs - args.target_depth))
        if res.max() > 0:
            p[:, 2] += res
            total += res
            zs = np.array([fk.sole_min(p[t], q[t], j[t]) for t in range(T)])
        lift_report = {"frames_penetrating": int((zs0 < args.target_depth).sum()),
                       "max_penetration_m": float(min(0.0, zs0.min())),
                       "max_lift_m": float(total.max()), "mean_lift_m": float(total.mean()),
                       "after_min_m": float(zs.min())}
        zs_final = zs
    else:
        zs_final = zs0

    bp = np.zeros((T, 1, 3), np.float32)
    bq = np.zeros((T, 1, 4), np.float32)
    for t in range(T):
        d = fk.forward(p[t], q[t], j[t])
        bp[t, 0] = d.xpos[fk.bid0]
        bq[t, 0] = d.xquat[fk.bid0]

    # speed statistics (horizontal, world frame, 50 Hz)
    v = np.linalg.norm(np.diff(bp[:, 0, :2], axis=0), axis=1) * args.out_fps
    meta = {
        "name": args.name or args.out.stem,
        "source_npz": str(args.npz), "source_format": str(src["source_format"]) if "source_format" in src.files else None,
        "source_data": str(src["source_data"]) if "source_data" in src.files else None,
        "source_sequence_key": str(src["source_sequence_key"]) if "source_sequence_key" in src.files else None,
        "smpl_scale": float(np.asarray(src["smpl_scale"]).reshape(-1)[0]) if "smpl_scale" in src.files else None,
        "ground_z": float(np.asarray(src["ground_z"]).reshape(-1)[0]) if "ground_z" in src.files else None,
        "fps_in": fps_in, "frames_in": [a, b], "frames_out": int(T), "fps_out": args.out_fps,
        "duration_s": float(duration), "perm_urdf_to_mjcf": perm,
        "sole_z_before_lift": {"min": float(zs0.min()), "mean": float(zs0.mean()), "p5": float(np.percentile(zs0, 5))},
        "sole_z_final": {"min": float(zs_final.min()), "mean": float(zs_final.mean())},
        "lift": lift_report,
        "speed_mps": {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "max": float(v.max()),
                      "path_m": float(np.sum(np.linalg.norm(np.diff(bp[:, 0, :2], axis=0), axis=1))),
                      "net_disp_m": float(np.linalg.norm(bp[-1, 0, :2] - bp[0, 0, :2]))},
        "root_z": {"min": float(bp[:, 0, 2].min()), "max": float(bp[:, 0, 2].max())},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, fps=np.float32(args.out_fps), joint_pos=j.astype(np.float32),
             body_pos_w=bp, body_quat_w=bq, joint_names=np.array(fk.mj_order), source=args.npz.name)
    Path(str(args.out) + ".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"[umr->pm] {args.npz.name} [{a},{b}) {fps_in:.0f}Hz -> {T}f@{args.out_fps:.0f} ({duration:.2f}s) "
          f"v_mean={v.mean():.2f} sole_z min/mean={zs_final.min():.3f}/{zs_final.mean():.3f} lift={lift_report is not None}")


if __name__ == "__main__":
    main()
