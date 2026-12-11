#!/usr/bin/env python3
"""Per-phase sim2real metrics for an F1 PartyMimic ONNX policy (CPU MuJoCo, ucloud).

The acceptance tool ``tools/f1_sim2sim.py`` reports whole-clip tracking errors. The real-robot replay
showed three phase-specific gaps, so this tool replays the same baked-reference ONNX and reports, per
contact phase (single support / flight / double support, from the foot-contact forces):

  * ankle tracking error: |q_ankle - q_ref_ankle| (rad) and |q_ankle - (q0 + action_scale*a)_ankle|,
    mean and p95 over the four ankle joints;
  * ankle torque: |actuator_force| of the four ankle joints (N·m), mean and p95;
  * wy_std: standard deviation of the root-frame angular velocity y (rad/s) in the phase; the real
    robot's 4 Hz pitch micro-oscillation was reported as wy_std 0.41 vs MuJoCo 0.25;
  * base pitch: asin(-R[2,0]) (deg), mean and |mean|;
  * CoM_x: whole-body CoM ahead of the mid-ankle point in the root heading frame (m, forward +).

Conditions (``--condition``):
  nominal    training-nominal physics and noise-free observation (the deployment configuration);
  real_proxy a seeded perturbation set: kp/kd x0.95-1.05, armature x0.95-1.1, passive damping
             x0.7-1.5, effort limit x0.9-1.0, action lag 1-2 substeps, observation noise
             (0.015 rad / 0.6 rad/s / 0.25 rad/s / 0.06 / 0.06), 0-1 step observation delay, IMU tilt
             +-0.02 rad, gyro bias +-0.012 rad/s, foot friction 0.6-1.0, foot-sphere solref
             0.01-0.025 s / 0.9-1.6, com_body local -3 cm (whole-body -0.56 cm). Except for the
             observation delay, these are inside the dr_v1 training ranges; the observation delay is
             not trained (stateful chain disabled by train.py's CUDA-graph assert).
  hard       the same with wider ranges (kp/kd 0.8-1.2, effort 0.7-1.0, tilt +-3 deg, friction 0.3-1.0).

v2 (2026-12-11, sim2real fix #2). The v1 numbers keep their values (baked nominal reproduces the A22 JSON key by key);
added:
  * deploy-graph mode: ``--deploy_onnx <deploy.onnx> --motion <clip>.npz`` replays the deployed graph
    (proprio [930] / root_quat_hist [80] / ref_joint_pos [348] / ref_root [84] -> action [29]) with the
    robot-side input construction of tools/f1_deploy_inputs.DeployInputs. The reference is the motion npz.
    Sensing perturbations in this mode are applied to the sensors (joint pos / vel, gyro, attitude
    quaternion); the baked mode keeps the v1 element-wise noise of the 93-vector. In deploy mode the
    gravity / relative-orientation noises are one small random attitude error per axis (the larger of the two
    half-ranges), because on the robot both come from the same attitude estimate.
  * conditions ``pitch_bias`` (an attitude pitch zero offset only), ``friction`` (foot / ground sliding friction
    only) and ``noise`` (the training observation noise only, dr_v1 levels); ``--friction`` / ``--pitch_bias_deg``
    override them on any condition, ``--reset_joint_noise`` perturbs the joint angles at frame 0 (stability probe).
    Sign of the pitch bias: + = the reported attitude is nose-down relative to the truth by that angle (a body-frame
    rotation about +y; it rotates the gravity vector and the reference-relative orientation together, as an attitude
    estimate with a pitch zero offset does on the robot). ``pitch`` itself is asin(-R[2,0]): + = leaning forward.
  * drift: root xy displacement / velocity of the robot relative to the reference, whole clip and per reference
    step, in the reference heading frame.
  * foot slip at the physics-substep rate: velocity of the foot material point under the centre of pressure while
    the foot is loaded (sliding, not heel-to-toe rolling; mj_objectVelocity + the lever arm of the CoP), per stance
    and whole clip; ``--debug_slip`` checks it against the finite difference of that material point. The written
    <out>_motion.npz is also read by tools/f1_gait_metrics.py (50 Hz sole-centre stance speed, the walk-gate W6
    definition) for the robot and for the reference.
  * CoM / CoP relative to the stance foot in single support: position from heel (0) to toe (1), share of frames
    with the CoM ground projection ahead of the toe / on the front quarter, toe margin.
  * two v1 defects fixed: the ground geoms were looked up as "geoms of the world body", which is empty for
    build_model (the plane lives in a body named "terrain"), so every v1 friction condition silently ran at
    friction 1.0 (MuJoCo takes the max of a pair); and a data.cvel-based point velocity is wrong (cvel's rotation is
    not world-aligned). v1 real_proxy / hard results must be read as friction 1.0.

Usage (on ucloud):
  python tools/f1_sim2real_metrics.py --onnx <policy.onnx> --condition real_proxy --seed 0 \
      --out_npz eval/x.npz --out_json eval/x.json --ankle_scale_mult 0.5
  python tools/f1_sim2real_metrics.py --deploy_onnx <p>_deploy.onnx --motion <clip>.npz --condition pitch_bias \
      --pitch_bias_deg 1.0 --out_json eval/x.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f1_sim2sim import (  # noqa: E402
    DECIMATION, REPO, OnnxPolicy, apply_mujoco_cfg, build_model, f1_tables, gains, gradient, mat_to_6d, quat_to_mat,
    so3_log,
)
from f1_deploy_inputs import DeployInputs  # noqa: E402

TOOL_VERSION = "v2.1 (2026-12-11; body-frame gyro fix under sensing conditions, mj_setConst after the armature override)"
ANKLE = [4, 5, 10, 11]  # left/right ankle pitch, roll (F1_JOINT_NAMES order)
# com_body (lumbar_pitch_link) is 6.0571 kg of the 32.2196 kg F1 (18.8 %); a body_ipos offset there moves
# the whole-body CoM by 0.188 x the local offset. The training DR's com_range x +-4 cm is therefore a
# whole-body CoM range of +-0.75 cm, and the com_lean -3 cm local offset below is only -0.56 cm whole-body.
COM_BODY_MASS_FRAC = 6.0571 / 32.2196
FOOT_GEOMS = [f"{s}_ankle_roll_sphere{k}" for s in ("left", "right") for k in range(4)]
FOOT_CORNERS = {
    "left": [(-0.0967, -0.0395, -0.0337), (0.1071, -0.0395, -0.0337),
             (-0.0967, 0.0365, -0.0337), (0.1071, 0.0365, -0.0337)],
    "right": [(-0.0967, -0.0365, -0.0337), (0.1071, -0.0365, -0.0337),
              (-0.0967, 0.0395, -0.0337), (0.1071, 0.0395, -0.0337)],
}
HEEL_X, TOE_X = -0.0967, 0.1071  # sole corner x in the ankle_roll frame (m): +x = toward the toe
FOOT_LEN = TOE_X - HEEL_X
LOAD_MIN_N = 5.0  # a foot counts as loaded above this normal force (N; the robot weighs 316 N)
STANCE_MIN_SUB = 10  # 10 physics substeps = 50 ms
SUB_DT = 0.02 / DECIMATION
DEPLOY_ATT_NOISE = 0.06  # deploy mode: random attitude error per axis (rad) standing in for the gravity / rel-ori noises
TRACKED = ["base_link", "left_hip_roll", "left_knee_pitch", "left_ankle_roll", "right_hip_roll", "right_knee_pitch",
           "right_ankle_roll", "lumbar_pitch_link", "left_shoulder_roll_link", "left_elbow_pitch_link",
           "left_wrist_roll_link", "right_shoulder_roll_link", "right_elbow_pitch_link", "right_wrist_roll_link"]  # fmt: skip
SIDES = ("left", "right")


def so3_exp(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def _zero_noise() -> dict:
    return dict(joint_pos=0.0, joint_vel=0.0, ang_vel=0.0, gravity=0.0, ref_ori=0.0)


def sample_condition(name: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)

    def base(**kw) -> dict:
        c = dict(name=name, seed=seed, kp_scale=1.0, kd_scale=1.0, armature_scale=1.0, damping_scale=1.0,
                 effort_scale=1.0, lag=(0, 0), noise=_zero_noise(), obs_delay=0, imu_tilt=[0.0, 0.0],
                 gyro_bias=[0.0, 0.0, 0.0], friction=None, solref=None, com_offset=None, dyn=False, sense=False)
        c.update(kw)
        return c

    if name == "nominal":
        return base()
    if name == "real_proxy":
        # calibrated so the deployed baseline completes the clip: contact / actuator / mass terms only
        # (the reported gaps are tracking and oscillation gaps, not falls); observation noise, delay and
        # IMU tilt are added in the ``hard`` condition. The CoM offset is a com_body LOCAL -3 cm offset,
        # i.e. only -0.56 cm whole-body (the user's +2.6..3.2 cm whole-body is NOT covered here).
        return base(
            dyn=True, sense=True,
            kp_scale=float(rng.uniform(0.95, 1.05)), kd_scale=float(rng.uniform(0.95, 1.05)),
            armature_scale=float(rng.uniform(0.95, 1.1)), damping_scale=float(rng.uniform(0.7, 1.5)),
            effort_scale=float(rng.uniform(0.9, 1.0)), lag=(1, 2),
            noise=dict(joint_pos=0.015, joint_vel=0.6, ang_vel=0.25, gravity=0.06, ref_ori=0.06),
            obs_delay=int(rng.integers(0, 2)),
            imu_tilt=[float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.02, 0.02))],
            gyro_bias=[float(rng.uniform(-0.012, 0.012)) for _ in range(3)],
            friction=float(rng.uniform(0.6, 1.0)),
            solref=[float(rng.uniform(0.01, 0.025)), float(rng.uniform(0.9, 1.6))],
            com_offset=[-0.03, 0.0, 0.0],
        )
    if name == "com_lean":
        # gap 3 only: a com_body (lumbar_pitch_link) local offset, nominal physics otherwise. The default
        # -3 cm is a LOCAL offset: whole-body CoM shift = 0.188 x 3 = 0.56 cm (the user's +2.6..3.2 cm
        # whole-body would need -14..-17 cm local or a payload term; see --com_whole_body_cm).
        return base(sense=True, friction=1.0, solref=[0.02, 1.0], com_offset=[-0.03, 0.0, 0.0])
    if name == "hard":
        return base(
            dyn=True, sense=True,
            kp_scale=float(rng.uniform(0.8, 1.2)), kd_scale=float(rng.uniform(0.8, 1.2)),
            armature_scale=float(rng.uniform(0.8, 1.3)), damping_scale=float(rng.uniform(0.4, 2.5)),
            effort_scale=float(rng.uniform(0.7, 1.0)), lag=(2, 4),
            noise=dict(joint_pos=0.03, joint_vel=1.0, ang_vel=0.4, gravity=0.1, ref_ori=0.1),
            obs_delay=int(rng.integers(0, 2)),
            imu_tilt=[float(rng.uniform(-0.052, 0.052)), float(rng.uniform(-0.052, 0.052))],
            gyro_bias=[float(rng.uniform(-0.03, 0.03)) for _ in range(3)],
            friction=float(rng.uniform(0.3, 1.0)),
            solref=[float(rng.uniform(0.002, 0.03)), float(rng.uniform(0.6, 2.5))],
        )
    if name == "pitch_bias":
        # v2: an attitude pitch zero offset only (nominal physics, no noise / lag / delay)
        return base(sense=True)
    if name == "friction":
        # v2: foot / ground sliding friction only (nominal physics and sensing otherwise)
        return base(friction=1.0)
    if name == "noise":
        # v2: the training observation noise only (dr_v1 levels; no lag / delay / dynamics / tilt change)
        return base(sense=True, noise=dict(joint_pos=0.02, joint_vel=0.8, ang_vel=0.3, gravity=0.08, ref_ori=0.08))
    raise ValueError(name)


def apply_condition(model, cond: dict, names: list[str], ctrl_adr: np.ndarray, dadr: np.ndarray) -> dict:
    applied = {}
    gids = [model.geom(n).id for n in FOOT_GEOMS]
    # build_model puts the plane in a body named "terrain": "geoms of the world body" is an empty list there (v1 bug:
    # the ground kept friction 1.0 and MuJoCo's max-of-pair rule cancelled every friction condition of v1)
    ground = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    if cond["dyn"]:
        for i in range(len(names)):
            model.actuator_gainprm[ctrl_adr[i], 0] *= cond["kp_scale"]
            model.actuator_biasprm[ctrl_adr[i], 1] *= cond["kp_scale"]
            model.actuator_biasprm[ctrl_adr[i], 2] *= cond["kd_scale"]
            model.actuator_forcerange[ctrl_adr[i], :] *= cond["effort_scale"]
            model.dof_armature[dadr[i]] *= cond["armature_scale"]
            model.dof_damping[dadr[i]] *= cond["damping_scale"]
    if cond["friction"] is not None:
        for g in gids + ground:
            model.geom_friction[g, 0] = cond["friction"]
            if cond["solref"] is not None:
                model.geom_solref[g, 0] = cond["solref"][0]
                model.geom_solref[g, 1] = cond["solref"][1]
        applied.update(friction_geoms=len(gids), ground_geoms=len(ground), friction=cond["friction"])
    if cond.get("com_offset") is not None:
        bid = model.body("lumbar_pitch_link").id
        model.body_ipos[bid, :3] += np.array(cond["com_offset"])
        applied["com_offset"] = list(cond["com_offset"])
    return applied


def _runs(mask: np.ndarray) -> tuple[int, int]:
    """(number of contiguous True runs, longest run in frames) of a boolean phase mask."""
    m = np.asarray(mask, int)
    d = np.diff(np.concatenate(([0], m, [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    lens = ends - starts
    return int(len(lens)), int(lens.max()) if len(lens) else 0


def _segments(mask: np.ndarray, min_len: int = 1, max_gap: int = 0) -> list[tuple[int, int]]:
    """[a, b) runs of True of at least min_len samples; gaps of at most max_gap False samples are bridged."""
    m = np.asarray(mask, bool)
    if max_gap > 0:
        idx = np.flatnonzero(m)
        if len(idx):
            gaps = np.flatnonzero(np.diff(idx) <= max_gap + 1)
            for i in gaps:
                m[idx[i]:idx[i + 1] + 1] = True
    d = np.diff(np.concatenate(([0], m.astype(int), [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_len]


def _mean(x) -> float:
    x = np.asarray(x, float)
    return round(float(x.mean()), 4) if len(x) else None


def _pct(x, q) -> float:
    x = np.asarray(x, float)
    return round(float(np.percentile(x, q)), 4) if len(x) else None


class NpzReference:
    """Reference states of a 50 Hz PartyMimic npz, in the layout of the baked ONNX outputs:
    (q, qd, body_pos (B,3), body_quat (B,4), body_linvel, body_angvel, next root quat)."""

    def __init__(self, motion: str, mjcf: str, names: list[str]):
        d = np.load(motion)
        fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        assert abs(fps - 50.0) < 1e-9, fps
        self.jq = np.asarray(d["joint_pos"], float)
        self.rp = np.asarray(d["body_pos_w"][:, 0], float)
        self.rq = np.asarray(d["body_quat_w"][:, 0], float)
        self.rq = self.rq / np.linalg.norm(self.rq, axis=1, keepdims=True)
        self.T = len(self.jq)
        dt = 1.0 / fps
        self.qd = gradient(self.jq, dt)
        self.rv = gradient(self.rp, dt)
        self.rR = np.array([quat_to_mat(q) for q in self.rq])
        self.rw = np.zeros_like(self.rp)
        self.rw[1:-1] = np.array([so3_log(self.rR[i + 1] @ self.rR[i - 1].T) for i in range(1, self.T - 1)]) / (2 * dt)
        self.rw[0] = so3_log(self.rR[1] @ self.rR[0].T) / dt
        self.rw[-1] = so3_log(self.rR[-1] @ self.rR[-2].T) / dt
        m = mujoco.MjModel.from_xml_path(mjcf)
        data = mujoco.MjData(m)
        qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
        bid = [m.body(n).id for n in TRACKED]
        self.bp = np.zeros((self.T, len(TRACKED), 3))
        for f in range(self.T):
            mujoco.mj_resetData(m, data)
            data.qpos[0:3], data.qpos[3:7], data.qpos[qadr] = self.rp[f], self.rq[f], self.jq[f]
            mujoco.mj_forward(m, data)
            self.bp[f] = data.xpos[bid]
        self.bq_all = np.repeat(self.rq[:, None, :], len(TRACKED), axis=1)

    def at(self, f: int):
        B = self.bp.shape[1]
        return (self.jq[f], self.qd[f], self.bp[f], self.bq_all[f], np.repeat(self.rv[f][None], B, 0),
                np.repeat(self.rw[f][None], B, 0), self.rq[min(f + 1, self.T - 1)])


def slip_stats(sub: dict, side: str) -> dict:
    """Stance-foot sliding of one foot from the substep records: the foot material point under the centre of
    pressure while the foot is loaded (normal force > LOAD_MIN_N)."""
    fn, v, yaw, pos = sub[f"fn_{side}"], sub[f"v_{side}"], sub[f"yaw_{side}"], sub[f"pos_{side}"]
    loaded = fn > LOAD_MIN_N
    speed = np.linalg.norm(v, axis=1)
    fwd = v[:, 0] * np.cos(yaw) + v[:, 1] * np.sin(yaw)
    out = dict(loaded_substeps=int(loaded.sum()), loaded_s=round(float(loaded.sum() * SUB_DT), 3))
    if not loaded.any():
        return out
    w = fn[loaded]
    out.update(
        slip_speed_mean_cms=round(float((speed[loaded] * w).sum() / w.sum() * 100), 3),
        slip_speed_p95_cms=round(float(np.percentile(speed[loaded], 95) * 100), 2),
        slip_fwd_mean_cms=round(float((fwd[loaded] * w).sum() / w.sum() * 100), 3),
        slipping_share_pct=round(float((speed[loaded] > 0.10).mean() * 100), 2),
    )
    per = []
    for a, b in _segments(loaded, STANCE_MIN_SUB, max_gap=2):
        ww = fn[a:b]
        per.append(dict(
            substeps=b - a,
            slip_path_cm=float(speed[a:b].sum() * SUB_DT * 100),
            net_fwd_cm=float(fwd[a:b].sum() * SUB_DT * 100),
            speed_mean_cms=float((speed[a:b] * ww).sum() / ww.sum() * 100),
            speed_peak_cms=float(speed[a:b].max() * 100),
            foot_origin_drift_cm=float(np.linalg.norm(pos[b - 1] - pos[a]) * 100),
        ))
    path = np.array([p["slip_path_cm"] for p in per])
    drift = np.array([p["foot_origin_drift_cm"] for p in per])
    out.update(
        stances=len(per),
        slip_per_stance_cm_mean=_mean(path), slip_per_stance_cm_p90=_pct(path, 90), slip_per_stance_cm_max=_pct(path, 100),
        slip_per_stance_fwd_cm_mean=_mean([p["net_fwd_cm"] for p in per]),
        stance_speed_mean_cms=_mean([p["speed_mean_cms"] for p in per]),
        stance_speed_peak_cms_max=_pct([p["speed_peak_cms"] for p in per], 100),
        foot_origin_drift_cm_mean=_mean(drift), foot_origin_drift_cm_p90=_pct(drift, 90),
    )
    return out


def drift_stats(root_xy: np.ndarray, ref_xy: np.ndarray, ref_R: np.ndarray, dt: float, ref_contact: np.ndarray) -> dict:
    """Root horizontal drift of the robot relative to the reference: displacement and velocity, whole clip and
    per reference step (a reference single-support run), in the reference heading frame."""
    d = root_xy - ref_xy
    yaw = np.arctan2(ref_R[:, 1, 0], ref_R[:, 0, 0])
    fwd, left = np.stack((np.cos(yaw), np.sin(yaw)), 1), np.stack((-np.sin(yaw), np.cos(yaw)), 1)
    # whole clip: the displacement relative to the frame-0 reference heading
    fwd_cm = (d * fwd[0]).sum(1) * 100
    lat_cm = (d * left[0]).sum(1) * 100
    v_r = gradient(root_xy, dt)
    v_ref = gradient(ref_xy, dt)
    dv_fwd = ((v_r - v_ref) * fwd).sum(1) * 100
    dv_lat = ((v_r - v_ref) * left).sum(1) * 100
    single = (ref_contact[:, 0] != ref_contact[:, 1])
    steps = []
    for a, b in _segments(single, 5):
        steps.append(dict(
            frames=b - a,
            drift_fwd_cm=float((((root_xy[b - 1] - ref_xy[b - 1]) - (root_xy[a] - ref_xy[a])) * fwd[a]).sum() * 100),
            step_len_robot_cm=float(np.linalg.norm(root_xy[b - 1] - root_xy[a]) * 100),
            step_len_ref_cm=float(np.linalg.norm(ref_xy[b - 1] - ref_xy[a]) * 100),
        ))
    out = dict(
        end_fwd_cm=round(float(fwd_cm[-1]), 3), end_lat_cm=round(float(lat_cm[-1]), 3),
        end_norm_cm=round(float(np.linalg.norm(d[-1]) * 100), 3),
        max_abs_fwd_cm=round(float(np.abs(fwd_cm).max()), 3), mean_norm_cm=_mean(np.linalg.norm(d, axis=1) * 100),
        at_half_fwd_cm=round(float(fwd_cm[len(fwd_cm) // 2]), 3),
        vel_bias_fwd_cms=_mean(dv_fwd), vel_bias_lat_cms=_mean(dv_lat),
        ref_steps=len(steps),
    )
    if steps:
        sf = np.array([s["drift_fwd_cm"] for s in steps])
        sl = np.array([s["step_len_robot_cm"] - s["step_len_ref_cm"] for s in steps])
        out.update(
            per_step_drift_fwd_cm_mean=_mean(sf), per_step_drift_fwd_cm_absmean=_mean(np.abs(sf)),
            per_step_drift_fwd_cm_max=_pct(sf, 100), per_step_drift_fwd_cm_min=_pct(sf, 0),
            per_step_len_err_cm_mean=_mean(sl), per_step_len_err_cm_absmean=_mean(np.abs(sl)),
            ref_step_len_cm_mean=_mean([s["step_len_ref_cm"] for s in steps]),
            steps=steps,
        )
    return out


def foot_frame_metrics(frames: dict) -> dict:
    """CoM ground projection and centre of pressure in the stance-foot frame on single-support frames.
    frames: dict of arrays over the single-support frames: u_com, lat_com (cm), u_cop, stance side."""
    u, lat, uc = frames["u_com"], frames["lat_com"], frames["u_cop"]
    uc = uc[~np.isnan(uc)]
    return dict(
        frames=int(len(u)),
        com_u_mean=_mean(u), com_u_p90=_pct(u, 90),
        com_ahead_of_toe_pct=round(float((u > 1.0).mean() * 100), 2),
        com_front_quarter_pct=round(float((u > 0.75).mean() * 100), 2),
        com_behind_heel_pct=round(float((u < 0.0).mean() * 100), 2),
        com_toe_margin_cm_mean=_mean((1.0 - u) * FOOT_LEN * 100), com_toe_margin_cm_min=_pct((1.0 - u) * FOOT_LEN * 100, 0),
        com_lat_cm_mean=_mean(lat),
        cop_u_mean=_mean(uc), cop_front_quarter_pct=round(float((uc > 0.75).mean() * 100), 2) if len(uc) else None,
        cop_toe_margin_cm_mean=_mean((1.0 - uc) * FOOT_LEN * 100) if len(uc) else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=None, help="baked ONNX (tools/export_onnx.py: obs_history + time_step)")
    ap.add_argument("--deploy_onnx", default=None, help="deploy ONNX (proprio / root_quat_hist / ref_joint_pos / ref_root)")
    ap.add_argument("--motion", default=None, help="deploy mode: the reference motion npz (50 Hz PartyMimic format)")
    ap.add_argument("--mjcf", default=str(REPO / "assets/f1/f1_party.xml"))
    ap.add_argument("--condition", default="nominal",
                    choices=("nominal", "real_proxy", "com_lean", "hard", "pitch_bias", "friction", "noise"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ankle_scale_mult", type=float, default=1.0)
    ap.add_argument("--com_whole_body_cm", type=float, default=None,
                    help="com_lean only: whole-body CoM backward shift in cm (positive = backward); converted to a "
                         "com_body local offset with local = whole_body / 0.188. Use 2.6..3.2 for the user's range.")
    ap.add_argument("--obs_delay", type=int, default=None, choices=(0, 1),
                    help="real_proxy/hard only: force the observation delay (0 or 1 policy step) instead of sampling it; "
                         "use 0 to attribute the real_proxy fall to the untrained observation delay.")
    ap.add_argument("--friction", type=float, default=None,
                    help="v2: foot / ground sliding friction of any condition (overrides the sampled value)")
    ap.add_argument("--pitch_bias_deg", type=float, default=0.0,
                    help="v2: attitude pitch zero offset in deg (+ = reported attitude nose-down), added on any condition")
    ap.add_argument("--reset_joint_noise", type=float, default=0.0,
                    help="v2: uniform perturbation (rad) of the joint angles at frame 0 (stability probe of the nominal roll-out)")
    ap.add_argument("--out_npz", default=None)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--label", default=None, help="policy name written to the JSON (default: the ONNX file stem)")
    ap.add_argument("--debug_slip", action="store_true",
                    help="self-check of the slip velocity: mj_objectVelocity vs a finite difference of the foot material point")
    args = ap.parse_args()
    assert (args.onnx is not None) != (args.deploy_onnx is not None), "exactly one of --onnx / --deploy_onnx"
    if args.deploy_onnx is not None:
        assert args.motion, "--deploy_onnx needs --motion"

    tables = f1_tables()
    names = list(tables["F1_JOINT_NAMES"])
    J = len(names)
    g = [gains(tables, n) for n in names]
    kp, kd, effort, armature = [x[0] for x in g], [x[1] for x in g], [x[2] for x in g], [x[3] for x in g]
    q0 = np.zeros(J)
    import re
    from f1_sim2sim import _default_joint_pos_dict, _tracked_bodies
    for k, v in _default_joint_pos_dict().items():
        for i, n in enumerate(names):
            if re.fullmatch(k, n):
                q0[i] = v
    alpha = np.array([0.25 * e / p for e, p in zip(effort, kp)])
    for i, n in enumerate(names):
        if n.startswith(("left_ankle", "right_ankle")):
            alpha[i] *= args.ankle_scale_mult
    assert list(_tracked_bodies()) == TRACKED

    deploy = args.deploy_onnx is not None
    if deploy:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.deploy_onnx, providers=["CPUExecutionProvider"])
        ins = {i.name: i.shape for i in sess.get_inputs()}
        outs = [o.name for o in sess.get_outputs()]
        assert {"proprio", "root_quat_hist", "ref_joint_pos", "ref_root"} <= set(ins) and "action" in outs, (ins, outs)
        P = 3 * J + 6
        H = int(ins["proprio"][0]) // P
        K = int(ins["ref_joint_pos"][0]) // J - 2
        assert H * P == int(ins["proprio"][0]) and H * 8 == int(ins["root_quat_hist"][0]) \
            and (K + 2) * J == int(ins["ref_joint_pos"][0]) and (K + 2) * 7 == int(ins["ref_root"][0]), (H, K, ins)
        dep = DeployInputs(args.motion, q0, H, K)
        ref = NpzReference(args.motion, args.mjcf, names)
        T = ref.T
        label = args.label or Path(args.deploy_onnx).name
        meta = dict(observation_history=str(H), control_dt="0.02", motion=Path(args.motion).stem,
                    inputs={k: list(v) for k, v in ins.items()})

        def ref_at(f):
            return ref.at(f)
    else:
        pol = OnnxPolicy(args.onnx)
        meta = pol.meta
        assert meta["joint_names"].split(",") == names, "ONNX joint order differs from f1_constants"
        assert np.allclose([float(x) for x in meta["action_scale"].split(",")], alpha), \
            f"action scale differs: onnx {meta['action_scale']} vs expected {alpha}"
        H = int(meta["observation_history"])
        T = int(meta["motion_num_frames"])
        label = args.label or Path(args.onnx).name

        def ref_at(f):
            return pol.query(obs_hist, f)[1:]

    dt = float(meta["control_dt"])
    if args.max_frames:
        T = min(T, args.max_frames)

    model = build_model(Path(args.mjcf), names, kp, kd, effort, armature)
    apply_mujoco_cfg(model)
    jid = [model.joint(n).id for n in names]
    qadr = np.array([model.jnt_qposadr[j] for j in jid])
    dadr = np.array([model.jnt_dofadr[j] for j in jid])
    ctrl_adr = np.array([model.actuator(f"motor_{n}").id for n in names])
    cond = sample_condition(args.condition, args.seed)
    if args.com_whole_body_cm is not None:
        cond["com_offset"] = [-(args.com_whole_body_cm / 100.0) / COM_BODY_MASS_FRAC, 0.0, 0.0]
        cond["com_whole_body_cm"] = args.com_whole_body_cm
    if args.obs_delay is not None:
        cond["obs_delay"] = args.obs_delay
    if args.friction is not None:
        cond["friction"] = args.friction
    pitch_bias = float(np.radians(args.pitch_bias_deg))
    cond["pitch_bias_deg"] = args.pitch_bias_deg
    cond_info = apply_condition(model, cond, names, ctrl_adr, dadr)

    data = mujoco.MjData(model)
    obs_dim = J * 2 + 3 + 3 + J + 6
    obs_hist = np.zeros((1, H, obs_dim), np.float32)
    rng = np.random.default_rng(1000 + args.seed)
    foot_bid = {s: model.body(f"{s}_ankle_roll").id for s in SIDES}
    foot_gids = [model.geom(n).id for n in FOOT_GEOMS]
    foot_gset = {"left": set(foot_gids[:4]), "right": set(foot_gids[4:])}
    res6 = np.zeros(6)
    sense = cond["sense"]

    def foot_load():
        """Per foot: normal force (N), centre of pressure (world) and the horizontal velocity of the foot material
        point under it (world; mj_objectVelocity of the body frame origin plus the lever arm of the CoP), from the
        contacts of the last forward stage (vel2: legacy cvel-based point velocity, --debug_slip only)."""
        fn = {s: 0.0 for s in SIDES}
        cop = {s: np.zeros(3) for s in SIDES}
        vel = {s: np.zeros(3) for s in SIDES}
        vel2 = {s: np.zeros(3) for s in SIDES}
        for i in range(data.ncon):
            c = data.contact[i]
            for gg in (c.geom1, c.geom2):
                for s in SIDES:
                    if gg in foot_gset[s]:
                        mujoco.mj_contactForce(model, data, i, res6)
                        fn[s] += res6[0]
                        cop[s] += res6[0] * c.pos
                        break
        for s in SIDES:
            b = foot_bid[s]
            if fn[s] > 0.0:
                cop[s] /= fn[s]
                # mj_objectVelocity (public API; world orientation about the body-frame origin): cvel's rotational part
                # is not world-aligned, so a cvel-based point velocity is wrong (checked against a finite difference)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, b, res6, 0)
                vel[s] = res6[3:6] + np.cross(res6[0:3], cop[s] - data.xpos[b])
                vel2[s] = (data.cvel[b, 3:6] + np.cross(data.cvel[b, 0:3], cop[s] - data.xipos[b])) if args.debug_slip else vel[s]
        return fn, cop, vel, vel2

    def sensors():
        """The policy's sensors of the current robot state: joint pos / vel, root-frame gyro, attitude quaternion
        (deploy mode), after the sensing perturbation of the condition."""
        q = data.qpos[qadr].copy()
        qd = data.qvel[dadr].copy()
        w = data.qvel[3:6].copy()
        R = quat_to_mat(data.qpos[3:7])
        quat = data.qpos[3:7].copy()
        if sense:
            tilt = np.array([cond["imu_tilt"][0], cond["imu_tilt"][1] + pitch_bias, 0.0])
            if deploy and (cond["noise"]["gravity"] > 0 or cond["noise"]["ref_ori"] > 0):
                # deploy mode: the gravity / relative-orientation noises of v1 are one random attitude error per
                # axis with the larger of the two half-ranges (on the robot both come from the attitude estimate)
                att = max(cond["noise"]["gravity"], cond["noise"]["ref_ori"])
                tilt = tilt + rng.uniform(-att, att, 3)
            R_att = R @ so3_exp(tilt)
            # MuJoCo's free-joint qvel[3:6] is the angular velocity in the BODY frame (checked: a yaw-90 body with
            # qvel[3:6]=(1,0,0) rotates about its own x axis). The tilt is a body-frame mounting rotation, so only that
            # rotation applies to it. v1 / v2-before-fix used R_att.T @ qvel[3:6], i.e. rotated a body-frame vector by
            # R^T (axes mixed by the robot's yaw / attitude): every "sensing" condition of the CPU replay (pitch_bias,
            # noise, real_proxy, any magnitude) fed a corrupted gyro and fell (sim2real fix #2, 2026-12-11).
            w = so3_exp(tilt).T @ data.qvel[3:6] + np.array(cond["gyro_bias"])
            if deploy:
                from f1_sim2sim import mat_to_quat_wxyz
                quat = mat_to_quat_wxyz(R_att)
        else:
            R_att = R
        if sense and deploy:
            n = cond["noise"]
            q = q + rng.uniform(-n["joint_pos"], n["joint_pos"], J)
            qd = qd + rng.uniform(-n["joint_vel"], n["joint_vel"], J)
            w = w + rng.uniform(-n["ang_vel"], n["ang_vel"], 3)
        return q, qd, w, quat, R_att

    def obs_of(prev_action, R_ref):
        """Baked mode: partymimic.mdp.MDP.obs of the current state (v1 noise model, unchanged)."""
        q, qd, ang, _, R_att = sensors()
        o = np.concatenate((q - q0, qd, ang, -R_att[2, :], prev_action, mat_to_6d(R_att.T @ R_ref))).astype(np.float64)
        if sense:
            n = cond["noise"]
            h = np.concatenate((np.full(J, n["joint_pos"]), np.full(J, n["joint_vel"]), np.full(3, n["ang_vel"]),
                                np.full(3, n["gravity"]), np.zeros(J), np.full(6, n["ref_ori"])))
            o = o + rng.uniform(-h, h)
        return o.astype(np.float32)

    # ---- reference (per frame): FK for the CoM, feet and contact, as the robot side computes them ----
    ref_model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    ref_data = mujoco.MjData(ref_model)
    ref_qadr = np.array([ref_model.jnt_qposadr[ref_model.joint(n).id] for n in names])
    ref_ankle = [ref_model.body(f"{s}_ankle_roll").id for s in SIDES]
    ref_com_x = np.zeros(T)
    ref_pitch = np.zeros(T)
    ref_foot = np.zeros((T, 2, 3))
    ref_foot_R = np.zeros((T, 2, 3, 3))
    ref_com = np.zeros((T, 3))
    ref_contact = np.zeros((T, 2), bool)
    ref_u = []
    for f in range(T):
        jq_f, qd_f, bp_f, bq_f, bv_f, bw_f, nq_f = ref_at(f)
        mujoco.mj_resetData(ref_model, ref_data)
        ref_data.qpos[0:3] = bp_f[0]
        ref_data.qpos[3:7] = bq_f[0] / np.linalg.norm(bq_f[0])
        ref_data.qpos[ref_qadr] = jq_f
        mujoco.mj_forward(ref_model, ref_data)
        Rr = quat_to_mat(bq_f[0])
        midr = 0.5 * (ref_data.xpos[ref_ankle[0]] + ref_data.xpos[ref_ankle[1]])
        comr = ref_data.subtree_com[0]
        yawr = np.arctan2(Rr[1, 0], Rr[0, 0])
        ref_com_x[f] = np.cos(yawr) * (comr[0] - midr[0]) + np.sin(yawr) * (comr[1] - midr[1])
        ref_pitch[f] = np.arcsin(np.clip(-Rr[2, 0], -1.0, 1.0))
        ref_com[f] = comr
        for k, b in enumerate(ref_ankle):
            ref_foot[f, k] = ref_data.xpos[b]
            ref_foot_R[f, k] = ref_data.xmat[b].reshape(3, 3)
    ref_floor = np.quantile(ref_foot[:, :, 2], 0.05, axis=0)
    ref_vh = np.linalg.norm(gradient(ref_foot[:, :, :2], dt), axis=2)
    ref_contact = (ref_foot[:, :, 2] < ref_floor[None, :] + 0.015) & (ref_vh < 0.5)
    ref_single = ref_contact[:, 0] != ref_contact[:, 1]
    frames_com = {"u_com": [], "lat_com": [], "u_cop": []}
    for f in np.flatnonzero(ref_single):
        s = 0 if ref_contact[f, 0] else 1
        loc = ref_foot_R[f, s].T @ (ref_com[f] - ref_foot[f, s])
        ref_u.append(((loc[0] - HEEL_X) / FOOT_LEN, loc[1] * 100))
    ref_u = np.array(ref_u) if ref_u else np.zeros((0, 2))

    rec = {k: [] for k in ("q", "q_ref", "body_pos", "ref_p", "root_pos", "ref_root_pos", "root_quat",
                           "ref_root_quat", "actions", "ankle_tau", "wy", "pitch", "pitch_ref", "com_x",
                           "com_x_ref", "force_l", "force_r", "phase", "foot", "foot_R", "com", "cop")}
    sub = {k: [] for k in ("f", "com_xy")}
    for s in SIDES:
        for k in ("fn", "cop", "v", "yaw", "pos"):
            sub[f"{k}_{s}"] = []

    def record(f, jq_, bp_, bq_):
        q = data.qpos[qadr].copy()
        R = quat_to_mat(data.qpos[3:7])
        fn, cop, vel, _ = foot_load()
        fl, fr = fn["left"], fn["right"]
        phase = 0 if (fl < 1.0 and fr < 1.0) else (1 if (fl >= 1.0 and fr >= 1.0) else 2)  # 0 flight, 1 double, 2 single
        com = data.subtree_com[0]
        mid = 0.5 * (data.xpos[foot_bid["left"]] + data.xpos[foot_bid["right"]])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        com_x = np.cos(yaw) * (com[0] - mid[0]) + np.sin(yaw) * (com[1] - mid[1])
        rec["q"].append(q)
        rec["q_ref"].append(jq_.copy())
        rec["body_pos"].append(data.xpos[[model.body(n).id for n in TRACKED]].copy())
        rec["ref_p"].append(bp_.copy())
        rec["root_pos"].append(data.qpos[0:3].copy())
        rec["ref_root_pos"].append(bp_[0].copy())
        rec["root_quat"].append(data.qpos[3:7].copy())
        rec["ref_root_quat"].append(bq_[0].copy())
        rec["ankle_tau"].append(data.actuator_force[ctrl_adr[ANKLE]].copy())
        rec["wy"].append(float(data.qvel[4]))
        rec["pitch"].append(float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))))
        rec["com_x"].append(float(com_x))
        rec["pitch_ref"].append(float(ref_pitch[f]))
        rec["com_x_ref"].append(float(ref_com_x[f]))
        rec["force_l"].append(float(fl))
        rec["force_r"].append(float(fr))
        rec["phase"].append(phase)
        rec["foot"].append(np.stack((data.xpos[foot_bid["left"]].copy(), data.xpos[foot_bid["right"]].copy())))
        rec["foot_R"].append(np.stack((data.xmat[foot_bid["left"]].reshape(3, 3).copy(),
                                       data.xmat[foot_bid["right"]].reshape(3, 3).copy())))
        rec["com"].append(com.copy())
        rec["cop"].append(np.stack((cop["left"], cop["right"])))

    dbg_prev = {}  # --debug_slip: (cop, r_local, fn, vel, vel2) of the previous substep per foot
    dbg = []  # --debug_slip: (vel_cvel, vel_objvel, vel_finite_diff, fn) per loaded substep with a loaded predecessor

    def sub_sample(f):
        fn, cop, vel, vel2 = foot_load()
        sub["f"].append(f)
        sub["com_xy"].append(data.subtree_com[0, :2].copy())
        for s in SIDES:
            b = foot_bid[s]
            sub[f"fn_{s}"].append(fn[s])
            sub[f"cop_{s}"].append(cop[s].copy())
            sub[f"v_{s}"].append(vel[s][:2].copy())
            Rf = data.xmat[b].reshape(3, 3)
            sub[f"yaw_{s}"].append(float(np.arctan2(Rf[1, 0], Rf[0, 0])))
            sub[f"pos_{s}"].append(data.xpos[b, :2].copy())
            if args.debug_slip:
                # self-check: the material point that was under the CoP one substep earlier, moved with the foot
                p = dbg_prev.get(s)
                if p is not None and p[2] > LOAD_MIN_N and fn[s] > LOAD_MIN_N:
                    pos_now = data.xpos[b] + Rf @ p[1]
                    dbg.append((p[3].copy(), p[4].copy(), (pos_now - p[0]) / SUB_DT, p[2]))
                if fn[s] > LOAD_MIN_N:
                    dbg_prev[s] = (cop[s].copy(), Rf.T @ (cop[s] - data.xpos[b]), fn[s], vel[s].copy(), vel2[s].copy())
                else:
                    dbg_prev.pop(s, None)

    # reset on reference frame 0 (root pose / velocities / joints of the reference, a_prev = 0)
    jq, qd, bp, bq, bv, bw, nq = ref_at(0)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = bp[0]
    data.qpos[3:7] = bq[0] / np.linalg.norm(bq[0])
    data.qpos[qadr] = jq
    R0 = quat_to_mat(bq[0])
    data.qvel[0:3] = bv[0]
    data.qvel[3:6] = R0.T @ bw[0]
    data.qvel[dadr] = qd
    data.ctrl[ctrl_adr] = jq
    if args.reset_joint_noise > 0:  # v2: a tiny perturbation of the initial joint angles (stability probe)
        data.qpos[qadr] += np.random.default_rng(777 + args.seed).uniform(-args.reset_joint_noise, args.reset_joint_noise, J)
        data.ctrl[ctrl_adr] = data.qpos[qadr]
    mujoco.mj_forward(model, data)
    if deploy:
        dep.reset(*sensors()[:4])
        a = sess.run(["action"], dep.inputs())[0].astype(np.float64)
    else:
        obs_hist[:] = obs_of(np.zeros(J), R0)
        a = pol.query(obs_hist, 0)[0]
    prev_target = data.ctrl[ctrl_adr].copy()

    record(0, jq, bp, bq)
    f = 0
    fell_at = None
    while f < T - 1:
        target = q0 + alpha * a
        lag = 0 if f == 0 else int(rng.integers(cond["lag"][0], cond["lag"][1] + 1)) if sense else 0
        for k in range(DECIMATION):
            data.ctrl[ctrl_adr] = prev_target if k < lag else target
            mujoco.mj_step(model, data)
            sub_sample(f)
        prev_target = target.copy()
        rec["actions"].append(a.copy())
        f += 1
        if deploy:
            dep.act(a)  # a_prev = a, reference frame += 1
        jq, qd, bp, bq, bv, bw, nq = ref_at(f)
        record(f, jq, bp, bq)
        R = quat_to_mat(data.qpos[3:7])
        if data.qpos[2] < 0.25 or np.arccos(np.clip(R[2, 2], -1.0, 1.0)) > 0.8:
            fell_at = f
            break
        if f >= T - 1:
            break
        if deploy:
            if sense and cond["obs_delay"] == 1:
                a = sess.run(["action"], dep.inputs())[0].astype(np.float64)  # 1-step observation delay
                dep.observe(*sensors()[:4])
            else:
                dep.observe(*sensors()[:4])
                a = sess.run(["action"], dep.inputs())[0].astype(np.float64)
        else:
            o = obs_of(rec["actions"][-1], quat_to_mat(bq[0]))
            if sense and cond["obs_delay"] == 1:
                a = pol.query(obs_hist, f)[0]  # 1-step observation delay: act on the previous frame's history
                obs_hist = np.concatenate((obs_hist[:, 1:], o[None, None]), 1)
            else:
                obs_hist = np.concatenate((obs_hist[:, 1:], o[None, None]), 1)
                a = pol.query(obs_hist, f)[0]

    try:
        arrs = {}
        for _key in rec:
            arrs[_key] = np.array(rec[_key])
    except Exception:
        for _key in rec:  # diagnostics: name the record that cannot be packed
            try:
                np.array(rec[_key])
            except Exception as e:
                print(f"cannot pack rec[{_key!r}] ({len(rec[_key])} items, first {type(rec[_key][0])}): {e}",
                      file=sys.stderr, flush=True)
        raise
    suba = {}
    for _key in sub:
        suba[_key] = np.array(sub[_key])
    n = len(arrs["q"])
    phase_names = {0: "flight", 1: "double_support", 2: "single_support"}
    ankle_err_ref = np.abs(arrs["q"][:, ANKLE] - arrs["q_ref"][:, ANKLE]).mean(1)
    # the target that produced frame f is q0 + alpha * a_{f-1}; frame 0's target is the reset reference q
    a_prev = np.vstack(((jq - q0) / alpha, arrs["actions"][:n - 1])) if n > 1 else ((jq - q0) / alpha)[None]
    ankle_err_tgt = np.abs(arrs["q"][:, ANKLE] - (q0[ANKLE] + alpha[ANKLE] * a_prev[:, ANKLE])).mean(1)
    ankle_tau = np.abs(arrs["ankle_tau"]).mean(1)
    per_phase = {}
    for p, pname in phase_names.items():
        m = arrs["phase"] == p
        if m.sum() < 3:
            per_phase[pname] = dict(frames=int(m.sum()), valid=False)
            continue
        per_phase[pname] = dict(
            frames=int(m.sum()), fraction=round(float(m.mean()), 4), valid=True,
            segments=_runs(m)[0], longest_frames=_runs(m)[1], longest_s=round(_runs(m)[1] * dt, 3),
            ankle_err_ref_mean=round(float(ankle_err_ref[m].mean()), 4),
            ankle_err_ref_p95=round(float(np.percentile(ankle_err_ref[m], 95)), 4),
            ankle_err_target_mean=round(float(ankle_err_tgt[m].mean()), 4),
            ankle_torque_mean=round(float(ankle_tau[m].mean()), 3),
            ankle_torque_p95=round(float(np.percentile(ankle_tau[m], 95)), 3),
            wy_std=round(float(arrs["wy"][m].std()), 4),
            wy_abs_p95=round(float(np.percentile(np.abs(arrs["wy"][m]), 95)), 4),
            pitch_mean_deg=round(float(np.degrees(arrs["pitch"][m].mean())), 3),
            pitch_abs_mean_deg=round(float(np.degrees(np.abs(arrs["pitch"][m]).mean())), 3),
            pitch_rel_mean_deg=round(float(np.degrees((arrs["pitch"][m] - arrs["pitch_ref"][m]).mean())), 3),
            pitch_rel_abs_mean_deg=round(float(np.degrees(np.abs(arrs["pitch"][m] - arrs["pitch_ref"][m]).mean())), 3),
            com_x_mean_m=round(float(arrs["com_x"][m].mean()), 4),
            com_x_rel_mean_m=round(float((arrs["com_x"][m] - arrs["com_x_ref"][m]).mean()), 4),
            com_x_p95_m=round(float(np.percentile(arrs["com_x"][m], 95)), 4),
        )
    # whole-clip metrics (same definitions as tools/f1_sim2sim.py)
    local_err = np.zeros(n)
    from f1_sim2sim import yaw_mat
    for i in range(n):
        Hr = yaw_mat(quat_to_mat(arrs["root_quat"][i])).T
        Hf = yaw_mat(quat_to_mat(arrs["ref_root_quat"][i])).T
        pr = np.einsum("ij,bj->bi", Hr, arrs["body_pos"][i] - arrs["root_pos"][i])
        pf = np.einsum("ij,bj->bi", Hf, arrs["ref_p"][i] - arrs["ref_root_pos"][i])
        local_err[i] = np.linalg.norm(pr - pf, axis=1).mean()
    res = dict(
        tool=TOOL_VERSION, policy=label, graph="deploy" if deploy else "baked", condition=args.condition, seed=args.seed,
        perturbation=cond, applied=cond_info, motion=meta.get("motion"), frames_played=int(n), frames_total=int(T),
        success=fell_at is None, fell_at=fell_at,
        joint_err_rad=round(float(np.abs(arrs["q"] - arrs["q_ref"]).mean()), 5),
        body_err_local_m=round(float(local_err.mean()), 5),
        root_err_m=round(float(np.linalg.norm(arrs["root_pos"] - arrs["ref_root_pos"], axis=1).mean()), 5),
        min_base_z=round(float(arrs["root_pos"][:, 2].min()), 4),
        ankle_err_ref_mean=round(float(ankle_err_ref.mean()), 4),
        ankle_err_target_mean=round(float(ankle_err_tgt.mean()), 4),
        ankle_torque_mean=round(float(ankle_tau.mean()), 3),
        wy_std_all=round(float(arrs["wy"].std()), 4),
        pitch_mean_deg=round(float(np.degrees(arrs["pitch"].mean())), 3),
        pitch_rel_mean_deg=round(float(np.degrees((arrs["pitch"] - arrs["pitch_ref"]).mean())), 3),
        com_x_mean_m=round(float(arrs["com_x"].mean()), 4),
        com_x_rel_mean_m=round(float((arrs["com_x"] - arrs["com_x_ref"]).mean()), 4),
        per_phase=per_phase,
    )

    # ---- v2: drift, foot slip, CoM / CoP against the stance foot, step descriptors ----
    ref_R_all = np.array([quat_to_mat(q) for q in arrs["ref_root_quat"]])
    sub_f = suba["f"]
    sub_keep = sub_f < n  # substeps of the played frames only
    suba = {k: v[sub_keep] for k, v in suba.items()}
    v2 = dict(
        drift_robot=drift_stats(arrs["root_pos"][:, :2], arrs["ref_root_pos"][:, :2], ref_R_all, dt, ref_contact[:n]),
        slip={s: slip_stats(suba, s) for s in SIDES},
    )
    # CoM / CoP in the stance-foot frame on the robot's single-support frames
    fr_com = {"u_com": [], "lat_com": [], "u_cop": []}
    per_step_umax = []
    single = arrs["phase"] == 2
    for a_, b_ in _segments(single, 1):
        umax = []
        for i in range(a_, b_):
            s = 0 if arrs["force_l"][i] >= 1.0 else 1
            Rf = arrs["foot_R"][i, s]
            loc = Rf.T @ (arrs["com"][i] - arrs["foot"][i, s])
            locc = Rf.T @ (arrs["cop"][i, s] - arrs["foot"][i, s])
            u = (loc[0] - HEEL_X) / FOOT_LEN
            fr_com["u_com"].append(u)
            fr_com["lat_com"].append(loc[1] * 100)
            fr_com["u_cop"].append((locc[0] - HEEL_X) / FOOT_LEN if (arrs["force_l"][i] if s == 0 else arrs["force_r"][i]) > LOAD_MIN_N
                                   else np.nan)
            umax.append(u)
        per_step_umax.append(float(np.max(umax)))
    fr_com = {k: np.array(v) for k, v in fr_com.items()}
    ff = foot_frame_metrics(fr_com)
    ff["per_step_u_max_mean"] = _mean(per_step_umax)
    ff["per_step_u_over_toe_share_pct"] = round(float((np.array(per_step_umax) > 1.0).mean() * 100), 2) if per_step_umax else None
    v2["com_foot_robot"] = ff
    v2["com_foot_reference"] = dict(
        frames=int(len(ref_u)), com_u_mean=_mean(ref_u[:, 0]), com_u_p90=_pct(ref_u[:, 0], 90),
        com_ahead_of_toe_pct=round(float((ref_u[:, 0] > 1.0).mean() * 100), 2) if len(ref_u) else None,
        com_front_quarter_pct=round(float((ref_u[:, 0] > 0.75).mean() * 100), 2) if len(ref_u) else None,
        com_toe_margin_cm_mean=_mean((1.0 - ref_u[:, 0]) * FOOT_LEN * 100), com_lat_cm_mean=_mean(ref_u[:, 1]),
    )
    # 50 Hz gait metrics of tools/f1_gait_metrics.py (walk-gate W6 definitions) on the rollout and the reference
    if args.out_npz:
        outp = Path(args.out_npz)
        outp.parent.mkdir(parents=True, exist_ok=True)
        mot = str(outp)[:-4] + "_motion.npz"
        rmot = str(outp)[:-4] + "_ref_motion.npz"
        fps = int(round(1.0 / dt))
        np.savez(mot, fps=np.array(fps), joint_pos=arrs["q"], joint_names=np.array(names), body_names=np.array([TRACKED[0]]),
                 body_pos_w=arrs["root_pos"][:, None, :], body_quat_w=arrs["root_quat"][:, None, :])
        np.savez(rmot, fps=np.array(fps), joint_pos=arrs["q_ref"], joint_names=np.array(names), body_names=np.array([TRACKED[0]]),
                 body_pos_w=arrs["ref_root_pos"][:, None, :], body_quat_w=arrs["ref_root_quat"][:, None, :])
        from f1_gait_metrics import gait_metrics
        keep = ("slip_p50", "slip_p95", "slip_interior_p50", "slip_interior_p95", "slip_drift_cm_p50", "slip_drift_cm_p95",
                "slip_mid_drift_cm_p50", "slip_mid_drift_cm_p90", "stance_runs", "swing_apex_median_m", "swing_apex_p25_m",
                "cadence_steps_per_s", "flight_pct", "double_support_pct", "net_disp_m")
        for key, path in (("gait_robot", mot), ("gait_reference", rmot)):
            gm = gait_metrics(Path(path))
            v2[key] = {k: (round(gm[k], 4) if isinstance(gm[k], float) else gm[k]) for k in keep if k in gm}
    if args.debug_slip and dbg:
        # self-check of the slip velocity: mj_objectVelocity (used) vs the finite difference of the material point that
        # was under the CoP one substep earlier (the two must agree up to substep acceleration; norms in cm/s,
        # force-weighted). The legacy cvel-based point velocity is kept in the record to show why it is not used.
        v0 = np.stack([np.asarray(x[0])[:2] for x in dbg])
        v1 = np.stack([np.asarray(x[1])[:2] for x in dbg])
        v2d = np.stack([np.asarray(x[2])[:2] for x in dbg])
        wgt = np.array([float(x[3]) for x in dbg])
        wrms = lambda dv: round(float(np.sqrt((wgt[:, None] * dv ** 2).sum() / wgt.sum()) * 100), 2)  # noqa: E731
        wmean = lambda v: round(float((np.linalg.norm(v, axis=1) * wgt).sum() / wgt.sum() * 100), 2)  # noqa: E731
        n0, n2 = np.linalg.norm(v0, axis=1), np.linalg.norm(v2d, axis=1)
        v2["slip_selfcheck"] = dict(
            loaded_pairs=int(len(dbg)), mean_force_N=round(float(wgt.mean()), 1),
            speed_objvel_cms=wmean(v0), speed_cvel_legacy_cms=wmean(v1), speed_finite_diff_cms=wmean(v2d),
            rms_objvel_vs_fd_cms=wrms(v0 - v2d), rms_objvel_vs_cvel_legacy_cms=wrms(v0 - v1),
            corr_objvel_fd=round(float(np.corrcoef(n0, n2)[0, 1]), 3),
            speed_objvel_p50_cms=_pct(n0 * 100, 50), speed_objvel_p95_cms=_pct(n0 * 100, 95),
            speed_fd_p50_cms=_pct(n2 * 100, 50), speed_fd_p95_cms=_pct(n2 * 100, 95),
        )
    res["v2"] = v2
    print(json.dumps(res, indent=1))
    if args.out_npz:
        np.savez(args.out_npz, q=arrs["q"], body_pos=arrs["body_pos"], ref_p=arrs["ref_p"],
                 ref_q=arrs["q_ref"], root_pos=arrs["root_pos"], root_quat=arrs["root_quat"],
                 ref_root_pos=arrs["ref_root_pos"], ref_root_quat=arrs["ref_root_quat"],
                 actions=arrs["actions"], ankle_tau=arrs["ankle_tau"], wy=arrs["wy"], pitch=arrs["pitch"],
                 com_x=arrs["com_x"], pitch_ref=arrs["pitch_ref"], com_x_ref=arrs["com_x_ref"],
                 force_l=arrs["force_l"], force_r=arrs["force_r"], phase=arrs["phase"],
                 joint_names=np.array(names), body_names=np.array(TRACKED),
                 foot=arrs["foot"], foot_R=arrs["foot_R"], com=arrs["com"], cop=arrs["cop"],
                 ref_foot=ref_foot[:n], ref_foot_R=ref_foot_R[:n], ref_com=ref_com[:n], ref_contact=ref_contact[:n],
                 **{f"sub_{k}": v for k, v in suba.items()})
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
