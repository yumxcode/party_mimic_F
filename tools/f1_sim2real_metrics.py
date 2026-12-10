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

Usage (on ucloud):
  python tools/f1_sim2real_metrics.py --onnx <policy.onnx> --condition real_proxy --seed 0 \
      --out_npz eval/x.npz --out_json eval/x.json --ankle_scale_mult 0.5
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
    DECIMATION, REPO, OnnxPolicy, apply_mujoco_cfg, build_model, f1_tables, gains, mat_to_6d, quat_to_mat,
)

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


def so3_exp(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def sample_condition(name: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    if name == "nominal":
        return dict(name=name, seed=seed)
    if name == "real_proxy":
        # calibrated so the deployed baseline completes the clip: contact / actuator / mass terms only
        # (the reported gaps are tracking and oscillation gaps, not falls); observation noise, delay and
        # IMU tilt are added in the ``hard`` condition. The CoM offset is a com_body LOCAL -3 cm offset,
        # i.e. only -0.56 cm whole-body (the user's +2.6..3.2 cm whole-body is NOT covered here).
        return dict(
            name=name, seed=seed,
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
        return dict(name=name, seed=seed, kp_scale=1.0, kd_scale=1.0, armature_scale=1.0, damping_scale=1.0,
                    effort_scale=1.0, lag=(0, 0),
                    noise=dict(joint_pos=0.0, joint_vel=0.0, ang_vel=0.0, gravity=0.0, ref_ori=0.0),
                    obs_delay=0, imu_tilt=[0.0, 0.0], gyro_bias=[0.0, 0.0, 0.0], friction=1.0,
                    solref=[0.02, 1.0], com_offset=[-0.03, 0.0, 0.0])
    if name == "hard":
        return dict(
            name=name, seed=seed,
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
    raise ValueError(name)


def apply_condition(model, cond: dict, names: list[str], ctrl_adr: np.ndarray, dadr: np.ndarray) -> dict:
    if cond["name"] == "nominal":
        return {}
    for i in range(len(names)):
        model.actuator_gainprm[ctrl_adr[i], 0] *= cond["kp_scale"]
        model.actuator_biasprm[ctrl_adr[i], 1] *= cond["kp_scale"]
        model.actuator_biasprm[ctrl_adr[i], 2] *= cond["kd_scale"]
        model.actuator_forcerange[ctrl_adr[i], :] *= cond["effort_scale"]
        model.dof_armature[dadr[i]] *= cond["armature_scale"]
        model.dof_damping[dadr[i]] *= cond["damping_scale"]
    gids = [model.geom(n).id for n in FOOT_GEOMS]
    ground = [g for g in range(model.ngeom) if model.geom_bodyid[g] == 0]
    for g in gids + ground:
        model.geom_friction[g, 0] = cond["friction"]
        model.geom_solref[g, 0] = cond["solref"][0]
        model.geom_solref[g, 1] = cond["solref"][1]
    if cond.get("com_offset") is not None:
        bid = model.body("lumbar_pitch_link").id
        model.body_ipos[bid, :3] += np.array(cond["com_offset"])
    return dict(friction_geoms=len(gids), ground_geoms=len(ground))


def _runs(mask: np.ndarray) -> tuple[int, int]:
    """(number of contiguous True runs, longest run in frames) of a boolean phase mask."""
    m = np.asarray(mask, int)
    d = np.diff(np.concatenate(([0], m, [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    lens = ends - starts
    return int(len(lens)), int(lens.max()) if len(lens) else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--mjcf", default=str(REPO / "assets/f1/f1_party.xml"))
    ap.add_argument("--condition", default="nominal", choices=("nominal", "real_proxy", "com_lean", "hard"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ankle_scale_mult", type=float, default=1.0)
    ap.add_argument("--com_whole_body_cm", type=float, default=None,
                    help="com_lean only: whole-body CoM backward shift in cm (positive = backward); converted to a "
                         "com_body local offset with local = whole_body / 0.188. Use 2.6..3.2 for the user's range.")
    ap.add_argument("--obs_delay", type=int, default=None, choices=(0, 1),
                    help="real_proxy/hard only: force the observation delay (0 or 1 policy step) instead of sampling it; "
                         "use 0 to attribute the real_proxy fall to the untrained observation delay.")
    ap.add_argument("--out_npz", default=None)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--max_frames", type=int, default=0)
    args = ap.parse_args()

    tables = f1_tables()
    names = list(tables["F1_JOINT_NAMES"])
    g = [gains(tables, n) for n in names]
    kp, kd, effort, armature = [x[0] for x in g], [x[1] for x in g], [x[2] for x in g], [x[3] for x in g]
    q0 = np.zeros(len(names))
    import re
    from f1_sim2sim import _default_joint_pos_dict
    for k, v in _default_joint_pos_dict().items():
        for i, n in enumerate(names):
            if re.fullmatch(k, n):
                q0[i] = v
    alpha = np.array([0.25 * e / p for e, p in zip(effort, kp)])
    for i, n in enumerate(names):
        if n.startswith(("left_ankle", "right_ankle")):
            alpha[i] *= args.ankle_scale_mult

    pol = OnnxPolicy(args.onnx)
    meta = pol.meta
    assert meta["joint_names"].split(",") == names, "ONNX joint order differs from f1_constants"
    assert np.allclose([float(x) for x in meta["action_scale"].split(",")], alpha), \
        f"action scale differs: onnx {meta['action_scale']} vs expected {alpha}"
    H = int(meta["observation_history"])
    T = int(meta["motion_num_frames"])
    if args.max_frames:
        T = min(T, args.max_frames)
    dt = float(meta["control_dt"])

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
    cond_info = apply_condition(model, cond, names, ctrl_adr, dadr)

    data = mujoco.MjData(model)
    obs_dim = len(names) * 2 + 3 + 3 + len(names) + 6
    obs_hist = np.zeros((1, H, obs_dim), np.float32)
    rng = np.random.default_rng(1000 + args.seed)

    def obs_of(prev_action, R_ref):
        R = quat_to_mat(data.qpos[3:7])
        if cond["name"] != "nominal":
            tilt = np.array([cond["imu_tilt"][0], cond["imu_tilt"][1], 0.0])
            R_att = R @ so3_exp(tilt)
            ang = R_att.T @ data.qvel[3:6] + np.array(cond["gyro_bias"])
        else:
            R_att, ang = R, data.qvel[3:6]
        o = np.concatenate((data.qpos[qadr] - q0, data.qvel[dadr], ang, -R_att[2, :], prev_action,
                            mat_to_6d(R_att.T @ R_ref))).astype(np.float64)
        if cond["name"] != "nominal":
            n = cond["noise"]
            h = np.concatenate((np.full(len(names), n["joint_pos"]), np.full(len(names), n["joint_vel"]),
                                np.full(3, n["ang_vel"]), np.full(3, n["gravity"]), np.zeros(len(names)),
                                np.full(6, n["ref_ori"])))
            o = o + rng.uniform(-h, h)
        return o.astype(np.float32)

    def contact_forces():
        fl = fr = 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = c.geom1, c.geom2
            res = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, res)
            for g in (g1, g2):
                nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if nm.startswith("left_ankle_roll_sphere"):
                    fl += res[0]
                elif nm.startswith("right_ankle_roll_sphere"):
                    fr += res[0]
        return fl, fr

    # reset on reference frame 0
    jq, qd, bp, bq, bv, bw, nq = pol.query(obs_hist, 0)[1:]
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = bp[0]
    data.qpos[3:7] = bq[0] / np.linalg.norm(bq[0])
    data.qpos[qadr] = jq
    R0 = quat_to_mat(bq[0])
    data.qvel[0:3] = bv[0]
    data.qvel[3:6] = R0.T @ bw[0]
    data.qvel[dadr] = qd
    data.ctrl[ctrl_adr] = jq
    mujoco.mj_forward(model, data)
    obs_hist[:] = obs_of(np.zeros(len(names)), R0)
    a = pol.query(obs_hist, 0)[0]
    prev_target = data.ctrl[ctrl_adr].copy()

    rec = {k: [] for k in ("q", "q_ref", "body_pos", "ref_p", "root_pos", "ref_root_pos", "root_quat",
                           "ref_root_quat", "actions", "ankle_tau", "wy", "pitch", "pitch_ref", "com_x",
                           "com_x_ref", "force_l", "force_r", "phase")}
    foot_geoms = [model.geom(n).id for n in FOOT_GEOMS]
    left_g = set(foot_geoms[:4])
    right_g = set(foot_geoms[4:])

    # reference CoM / pitch per frame (FK of the reference poses; the same whole-body CoM definition as
    # the robot side), so the pitch / CoM numbers below are robot-minus-reference, not absolute pose.
    ref_model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    ref_data = mujoco.MjData(ref_model)
    ref_qadr = np.array([ref_model.jnt_qposadr[ref_model.joint(n).id] for n in names])
    ref_ankle = [ref_model.body(n).id for n in ("left_ankle_roll", "right_ankle_roll")]
    ref_com_x = np.zeros(T)
    ref_pitch = np.zeros(T)
    for f in range(T):
        jq_f, qd_f, bp_f, bq_f, bv_f, bw_f, nq_f = pol.query(obs_hist, f)[1:]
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

    def record(f, jq_, bp_, bq_):
        q = data.qpos[qadr].copy()
        R = quat_to_mat(data.qpos[3:7])
        fl, fr = contact_forces()
        phase = 0 if (fl < 1.0 and fr < 1.0) else (1 if (fl >= 1.0 and fr >= 1.0) else 2)  # 0 flight, 1 double, 2 single
        com = data.subtree_com[0]
        mid = 0.5 * (data.xpos[model.body("left_ankle_roll").id] + data.xpos[model.body("right_ankle_roll").id])
        yaw = np.arctan2(R[1, 0], R[0, 0])
        com_x = np.cos(yaw) * (com[0] - mid[0]) + np.sin(yaw) * (com[1] - mid[1])
        rec["q"].append(q)
        rec["q_ref"].append(jq_.copy())
        rec["body_pos"].append(data.xpos[[model.body(n).id for n in
                                          ("base_link", "left_hip_roll", "left_knee_pitch", "left_ankle_roll",
                                           "right_hip_roll", "right_knee_pitch", "right_ankle_roll",
                                           "lumbar_pitch_link", "left_shoulder_roll_link", "left_elbow_pitch_link",
                                           "left_wrist_roll_link", "right_shoulder_roll_link",
                                           "right_elbow_pitch_link", "right_wrist_roll_link")]].copy())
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

    record(0, jq, bp, bq)
    f = 0
    fell_at = None
    while f < T - 1:
        target = q0 + alpha * a
        lag = 0 if f == 0 else int(rng.integers(cond.get("lag", (0, 0))[0], cond.get("lag", (0, 0))[1] + 1)) \
            if cond["name"] != "nominal" else 0
        for k in range(DECIMATION):
            data.ctrl[ctrl_adr] = prev_target if k < lag else target
            mujoco.mj_step(model, data)
        prev_target = target.copy()
        rec["actions"].append(a.copy())
        f += 1
        jq, qd, bp, bq, bv, bw, nq = pol.query(obs_hist, f)[1:]
        record(f, jq, bp, bq)
        R = quat_to_mat(data.qpos[3:7])
        if data.qpos[2] < 0.25 or np.arccos(np.clip(R[2, 2], -1.0, 1.0)) > 0.8:
            fell_at = f
            break
        if f >= T - 1:
            break
        o = obs_of(rec["actions"][-1], quat_to_mat(bq[0]))
        if cond["name"] != "nominal" and cond["obs_delay"] == 1:
            a = pol.query(obs_hist, f)[0]  # 1-step observation delay: act on the previous frame's history
            obs_hist = np.concatenate((obs_hist[:, 1:], o[None, None]), 1)
        else:
            obs_hist = np.concatenate((obs_hist[:, 1:], o[None, None]), 1)
            a = pol.query(obs_hist, f)[0]

    arrs = {k: np.array(v) for k, v in rec.items()}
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
        policy=Path(args.onnx).name, condition=args.condition, seed=args.seed, perturbation=cond,
        applied=cond_info, motion=meta.get("motion"), frames_played=int(n), frames_total=int(T),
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
    print(json.dumps(res, indent=1))
    if args.out_npz:
        Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out_npz, q=arrs["q"], body_pos=arrs["body_pos"], ref_p=arrs["ref_p"],
                 ref_q=arrs["q_ref"], root_pos=arrs["root_pos"], root_quat=arrs["root_quat"],
                 ref_root_pos=arrs["ref_root_pos"], ref_root_quat=arrs["ref_root_quat"],
                 actions=arrs["actions"], ankle_tau=arrs["ankle_tau"], wy=arrs["wy"], pitch=arrs["pitch"],
                 com_x=arrs["com_x"], pitch_ref=arrs["pitch_ref"], com_x_ref=arrs["com_x_ref"],
                 force_l=arrs["force_l"], force_r=arrs["force_r"], phase=arrs["phase"],
                 joint_names=np.array(names), body_names=np.array(
                     ["base_link", "left_hip_roll", "left_knee_pitch", "left_ankle_roll", "right_hip_roll",
                      "right_knee_pitch", "right_ankle_roll", "lumbar_pitch_link", "left_shoulder_roll_link",
                      "left_elbow_pitch_link", "left_wrist_roll_link", "right_shoulder_roll_link",
                      "right_elbow_pitch_link", "right_wrist_roll_link"]))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
