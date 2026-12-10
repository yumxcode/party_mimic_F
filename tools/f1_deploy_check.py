#!/usr/bin/env python3
"""CPU MuJoCo rollout of a *deploy* ONNX (upstream tools/export_deploy_onnx.py layout) on one motion clip, building
the graph's raw inputs with tools/f1_deploy_inputs.DeployInputs — the same class a robot runtime uses — so the replay
validates the robot-side input construction. Writes the same rollout npz / <stem>_motion.npz / metrics json as
tools/f1_sim2sim.py, so tools/check_motion_f1.py, tools/f1_gait_metrics.py and tools/f1_acceptance_walk_run.py
(--deploy_onnx) consume the result unchanged.

Graph inputs per control step (float32, unbatched; H = history steps, K = goal frames, J = 29 joints) — see the
docstring of tools/f1_deploy_inputs.py:
  proprio [H*93], root_quat_hist [H*8], ref_joint_pos [(K+2)*J], ref_root [(K+2)*7]  ->  action [J]
Output: action [J]; joint target = q0 + action_scale * action under the training PD gains, 50 Hz.

Reset (as partymimic.evaluate): robot on reference frame 0 with its root velocities, a_prev = 0, both histories =
the first step repeated. The world frame is the motion frame (the robot is placed on the reference root pose); on a
robot, define the motion frame at start-up from the robot's pose (rel orientation = identity at frame 0).

usage: python tools/f1_deploy_check.py --onnx <deploy.onnx> --motion <clip>.npz --out eval/x.npz --json eval/x.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1_sim2sim as S  # noqa: E402
from f1_deploy_inputs import DeployInputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="deploy ONNX (inputs proprio / root_quat_hist / ref_joint_pos / ref_root)")
    ap.add_argument("--motion", required=True, help="PartyMimic motion npz (50 Hz): the reference")
    ap.add_argument("--mjcf", default=str(S.REPO / "assets/f1/f1_party.xml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--max_frames", type=int, default=0, help="debug: stop after this many frames (0: whole clip)")
    ap.add_argument("--dump_inputs", default=None, help="debug: save the graph inputs of every step (npz)")
    ap.add_argument("--ankle_scale_mult", type=float, default=1.0,
                    help="value of PM_F1_ANKLE_SCALE_MULT the policy was trained with (1.0 = baseline)")
    args = ap.parse_args()

    import onnxruntime as ort
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    ins = {i.name: i.shape for i in sess.get_inputs()}
    outs = [o.name for o in sess.get_outputs()]
    assert {"proprio", "root_quat_hist", "ref_joint_pos", "ref_root"} <= set(ins) and "action" in outs, (ins, outs)

    tables = S.f1_tables()
    names = list(tables["F1_JOINT_NAMES"])
    J = len(names)
    g = [S.gains(tables, n) for n in names]
    kp, kd, effort, armature = [x[0] for x in g], [x[1] for x in g], [x[2] for x in g], [x[3] for x in g]
    q0 = np.zeros(J)
    for k, v in S._default_joint_pos_dict().items():
        for i, n in enumerate(names):
            if re.fullmatch(k, n):
                q0[i] = v
    alpha = np.array([0.25 * e / p for e, p in zip(effort, kp)])
    for i, n in enumerate(names):
        if n.startswith(("left_ankle", "right_ankle")):
            alpha[i] *= args.ankle_scale_mult
    tracked = list(S._tracked_bodies())
    P = 3 * J + 6  # proprio entries per history step
    H = int(ins["proprio"][0]) // P
    K = int(ins["ref_joint_pos"][0]) // J - 2
    assert H * P == int(ins["proprio"][0]) and H * 8 == int(ins["root_quat_hist"][0]) and (K + 2) * 7 == int(ins["ref_root"][0]), (H, K, ins)

    # ---- reference (PartyMimic npz: body 0 = pelvis, wxyz, 50 Hz) and the robot-side input builder ----
    dep = DeployInputs(args.motion, q0, H, K)
    jq, rp, rq, T = dep.jq, dep.rp, dep.rq, dep.T
    if args.max_frames:
        T = min(T, args.max_frames)
    dt = 0.02
    rR = np.array([S.quat_to_mat(q) for q in rq])
    rv, qd = S.gradient(rp, dt), S.gradient(jq, dt)
    rw = np.zeros_like(rp)
    rw[1:-1] = np.array([S.so3_log(rR[i + 1] @ rR[i - 1].T) for i in range(1, len(rp) - 1)]) / (2 * dt)
    rw[0] = S.so3_log(rR[1] @ rR[0].T) / dt
    rw[-1] = S.so3_log(rR[-1] @ rR[-2].T) / dt
    m_ref = mujoco.MjModel.from_xml_path(args.mjcf)
    d_ref = mujoco.MjData(m_ref)
    qadr_ref = np.array([m_ref.jnt_qposadr[m_ref.joint(n).id] for n in names])
    bid_ref = [m_ref.body(n).id for n in tracked]
    bp = np.zeros((len(jq), len(tracked), 3))
    for f in range(len(jq)):
        mujoco.mj_resetData(m_ref, d_ref)
        d_ref.qpos[0:3], d_ref.qpos[3:7], d_ref.qpos[qadr_ref] = rp[f], rq[f], jq[f]
        mujoco.mj_forward(m_ref, d_ref)
        bp[f] = d_ref.xpos[bid_ref]

    # ---- physics (as f1_sim2sim: f1_party.xml + ground + mjlab-style PD) ----
    model = S.build_model(Path(args.mjcf), names, kp, kd, effort, armature)
    S.apply_mujoco_cfg(model)
    data = mujoco.MjData(model)
    jid = [model.joint(n).id for n in names]
    qadr = np.array([model.jnt_qposadr[j] for j in jid])
    dadr = np.array([model.jnt_dofadr[j] for j in jid])
    bid = [model.body(n).id for n in tracked]
    ctrl_adr = np.array([model.actuator(f"motor_{n}").id for n in names])

    def robot_obs():
        """The sensors of the current robot state: joint pos, joint vel, root-frame angular velocity (MuJoCo's free-joint
        qvel[3:6]), root quat wxyz (world = motion frame)."""
        return data.qpos[qadr].copy(), data.qvel[dadr].copy(), data.qvel[3:6].copy(), data.qpos[3:7].copy()

    dumped: list[dict] = []

    def action_at():
        """The deploy graph on the current histories; guard: the newest step must be the robot's state at this frame."""
        q, qd_, w_b, quat = robot_obs()
        R = S.quat_to_mat(quat)
        f = dep.f
        expect_last = np.concatenate((q - q0, qd_, w_b, -R[2, :], dep.a_prev, S.mat_to_6d(R.T @ rR[f]))).astype(np.float32)
        assert np.allclose(dep.obs_hist[-1], expect_last[:P], atol=3e-5), f"stale observation history at frame {f}"
        assert np.allclose(dep.quat_hist[-1], np.concatenate((quat / np.linalg.norm(quat), rq[f])), atol=1e-6), f"stale quat history at frame {f}"
        feed = dep.inputs()
        if args.dump_inputs:
            dumped.append({"f": f, **{k: v.copy() for k, v in feed.items()}, "obs_hist": np.concatenate((dep.obs_hist, np.zeros((H, 6), np.float32)), 1)})
        return sess.run(["action"], feed)[0].astype(np.float64)  # unbatched graph: output is (J,)

    # ---- reset on reference frame 0 (env.reset without noise / randomization) ----
    mujoco.mj_resetData(model, data)
    data.qpos[0:3], data.qpos[3:7], data.qpos[qadr] = rp[0], rq[0], jq[0]
    R0 = rR[0]
    data.qvel[0:3] = rv[0]
    data.qvel[3:6] = R0.T @ rw[0]
    data.qvel[dadr] = qd[0]
    data.ctrl[ctrl_adr] = jq[0]
    mujoco.mj_forward(model, data)
    dep.reset(*robot_obs())
    a = action_at()
    first_obs, first_action = dep.obs_hist[-1].copy(), a.copy()

    q_rec, p_rec, r_rec, rq_rec, pos_rec, f_rec, a_rec = [], [], [], [], [], [], []

    def record(f):
        q_rec.append(data.qpos[qadr].copy())
        p_rec.append(data.xpos[bid].copy())
        r_rec.append(np.array([data.xmat[b].reshape(3, 3).copy() for b in bid]))
        rq_rec.append(data.qpos[3:7].copy())
        pos_rec.append(data.qpos[0:3].copy())
        f_rec.append(f)

    def fallen():
        R = S.quat_to_mat(data.qpos[3:7])
        return data.qpos[2] < 0.25 or np.arccos(np.clip(R[2, 2], -1.0, 1.0)) > 0.8

    fell_at = None
    record(0)
    if fallen():
        fell_at = 0
    while fell_at is None and dep.f < T - 1:
        data.ctrl[ctrl_adr] = q0 + alpha * a
        for _ in range(S.DECIMATION):
            mujoco.mj_step(model, data)
        a_rec.append(a.copy())
        dep.act(a)  # a_prev = a, frame += 1
        f = dep.f
        record(f)
        if fallen() or f >= T - 1:
            if fallen():
                fell_at = f
            break
        dep.observe(*robot_obs())  # the observation of frame f, then its action
        a = action_at()

    q_rec, p_rec, r_rec, rq_rec, pos_rec = map(np.array, (q_rec, p_rec, r_rec, rq_rec, pos_rec))
    a_rec = np.array(a_rec)
    n = len(q_rec)
    fq, fp, frq, frp = jq[:n], bp[:n], rq[:n], rp[:n]

    joint_err = float(np.abs(q_rec - fq).mean())
    root_err = float(np.linalg.norm(pos_rec - frp, axis=1).mean())
    body_err = float(np.linalg.norm(p_rec - fp, axis=2).mean())
    local_err = np.zeros(n)
    for i in range(n):
        Hr, Hf = S.yaw_mat(r_rec[i, 0]).T, S.yaw_mat(S.quat_to_mat(frq[i])).T
        local_err[i] = np.linalg.norm(np.einsum("ij,bj->bi", Hr, p_rec[i] - pos_rec[i]) - np.einsum("ij,bj->bi", Hf, fp[i] - frp[i]), axis=1).mean()
    tilt = np.array([np.arccos(np.clip(r[0, 2, 2], -1.0, 1.0)) for r in r_rec])
    res = {
        "policy": Path(args.onnx).name, "deploy_onnx": True, "history": H, "goal_frames": K, "inputs": list(ins),
        "motion": Path(args.motion).stem, "frames_played": int(n), "frames_total": int(T), "success": fell_at is None, "fell_at": fell_at,
        "joint_err_rad": joint_err, "body_err_local_m": float(local_err.mean()), "body_err_m": body_err, "root_err_m": root_err,
        "min_base_z": float(pos_rec[:, 2].min()), "max_tilt_rad": float(tilt.max()),
        "first_obs_absmax": float(np.abs(first_obs).max()), "first_action_absmax": float(np.abs(first_action).max()),
        "mujoco": mujoco.__version__,
    }
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, q=q_rec, body_pos=p_rec, body_R=r_rec, root_pos=pos_rec, root_quat=rq_rec,
                 ref_p=fp, ref_q=fq, ref_root_pos=frp, ref_root_quat=frq, actions=a_rec,
                 frames=np.array(f_rec), joint_names=np.array(names), body_names=np.array(tracked))
        np.savez(str(args.out)[:-4] + "_motion.npz", fps=np.array(int(round(1.0 / dt))), joint_pos=q_rec,
                 joint_names=np.array(names), body_names=np.array([tracked[0]]),
                 body_pos_w=pos_rec[:, None, :], body_quat_w=rq_rec[:, None, :])
    if args.dump_inputs and dumped:
        np.savez(args.dump_inputs, f=np.array([x["f"] for x in dumped]), proprio=np.stack([x["proprio"] for x in dumped]),
                 root_quat_hist=np.stack([x["root_quat_hist"] for x in dumped]),
                 ref_joint_pos=np.stack([x["ref_joint_pos"] for x in dumped]), ref_root=np.stack([x["ref_root"] for x in dumped]),
                 obs_hist=np.stack([x["obs_hist"] for x in dumped]))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
