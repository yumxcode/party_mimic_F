"""Replay the deploy ONNX with the robot-side input construction (tools/f1_deploy_inputs.DeployInputs, as on the real
robot) in PartyMimic's training simulator (mjlab / MuJoCo-Warp). Cross-check of the two replay stacks: the physics is
the training physics of tools/f1_native_replay_fix2.py, the policy is the exported fp32 graph instead of the torch
checkpoint, and the attitude offset is applied to the measured orientation / angular velocity exactly as the patched
MDP.obs does (R_att = R @ so3_exp([roll, pitch, 0]), w_b = R_att^T w).

Run inside the PartyMimic checkout (ucloud):
  PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT=0.5 MUJOCO_GL=disable PYTHONPATH=src .venv/bin/python \
      /workspace/party_mimic_F/tools/f1_native_replay_onnx.py --motion <clip>.npz --deploy_onnx <deploy.onnx> \
      --tilt_pitch_deg -0.5 --out <name>.npz
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import onnxruntime as ort
import torch

from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.rotations import mat_to_quat, so3_exp
from partymimic.robot import get_robot

sys.path.insert(0, "/workspace/party_mimic_F/tools")
from f1_deploy_inputs import DeployInputs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--motion", required=True)
ap.add_argument("--deploy_onnx", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tilt_pitch_deg", type=float, default=0.0)
ap.add_argument("--tilt_roll_deg", type=float, default=0.0)
ap.add_argument("--friction", type=float, default=None)
args = ap.parse_args()

dev = "cuda:0"
robot = get_robot("f1")
kin = Kinematics(robot, dev)
motion = MotionLib([args.motion], kin, dev, robot.load_motion)
motion.set_interface("joint", robot.tracked_bodies, "none")
layout = XiLayout(robot, dev)
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, xi_layout=layout)
env = TrackingSim(make_sim(robot), 1, robot, motion, mdp, dev, eval_mode=True, randomize=False)
if args.friction is not None:
    ids = torch.cat((env.randomizer.friction_geoms, env.randomizer.ground_geoms))
    env.sim.model.geom_friction[0, ids, 0] = args.friction
sess = ort.InferenceSession(args.deploy_onnx, providers=["CPUExecutionProvider"])
ins = {i.name: i.shape for i in sess.get_inputs()}
J = robot.num_joints
H = int(ins["proprio"][0]) // (3 * J + 6)
K = int(ins["ref_joint_pos"][0]) // J - 2
q0 = np.array(robot.default_joint_pos_list())
dep = DeployInputs(args.motion, q0, H, K)
so3 = so3_exp(torch.tensor([np.radians(args.tilt_roll_deg), np.radians(args.tilt_pitch_deg), 0.0], device=dev, dtype=torch.float32))
print(f"deploy graph {args.deploy_onnx}: inputs {ins}; clip {motion.names[0]} ({int(motion.clip_len[0])} frames); "
      f"tilt roll/pitch {args.tilt_roll_deg}/{args.tilt_pitch_deg} deg, friction {args.friction}", flush=True)

env.done_eval[:] = False
env.failed_eval[:] = False
env.reset(torch.arange(1, device=dev), motion.clip_start.clone())
rec = {k: [] for k in ("root_p", "root_R", "q", "f", "alive", "term", "ref_root_p", "ref_root_R", "ref_q", "actions", "qd", "w", "v")}
with torch.no_grad():
    ready = False
    while not bool(env.done_eval.all()):
        S = env.state()
        R_att = S[1][0] @ so3
        sens = (S[4][0].cpu().numpy(), S[5][0].cpu().numpy(), (R_att.T @ S[3][0]).cpu().numpy(), mat_to_quat(R_att).cpu().numpy())
        if ready:
            dep.observe(*sens)
        else:
            dep.reset(*sens)
            ready = True
        a_np = np.asarray(sess.run(["action"], dep.inputs())[0], np.float64).reshape(-1)
        assert a_np.shape == (J,), a_np.shape
        a = torch.as_tensor(a_np, dtype=torch.float32, device=dev).unsqueeze(0)
        rec["actions"].append(a_np.copy())
        rec["qd"].append(S[5][0].cpu().numpy()), rec["w"].append(S[3][0].cpu().numpy()), rec["v"].append(S[2][0].cpu().numpy())
        alive = ~env.done_eval.clone()
        rec["root_p"].append(S[0][0].cpu()), rec["root_R"].append(S[1][0].cpu()), rec["q"].append(S[4][0].cpu())
        rec["f"].append(int(env.f[0])), rec["alive"].append(bool(alive[0]))
        rec["ref_root_p"].append(motion.root_p[env.f][0].cpu()), rec["ref_q"].append(motion.q[env.f][0].cpu())
        rec["ref_root_R"].append(motion.root_R[env.f][0].cpu())
        out = env.step(a)
        dep.act(a_np)
        rec["term"].append(bool(out["term"][0]))
        if not bool(alive[0]):
            break

alive = np.array(rec["alive"])
n = int(alive.sum())
T = int(motion.clip_len[0])
q = np.stack(rec["q"])[:n]
rq = np.stack(rec["ref_q"])[:n]
rp = np.stack(rec["root_p"])[:n]
rrp = np.stack(rec["ref_root_p"])[:n]
Rm = np.stack(rec["root_R"])[:n]
Rr = np.stack(rec["ref_root_R"])[:n]
pitch = np.arcsin(np.clip(-Rm[:, 2, 0], -1, 1))
pitch_ref = np.arcsin(np.clip(-Rr[:, 2, 0], -1, 1))
yaw_ref = np.arctan2(Rr[:, 1, 0], Rr[:, 0, 0])
v = np.gradient(rp[:, :2], 0.02, axis=0)
v_ref = np.gradient(rrp[:, :2], 0.02, axis=0)
fwd = np.stack((np.cos(yaw_ref), np.sin(yaw_ref)), 1)
res = {"clip": motion.names[0], "deploy_onnx": args.deploy_onnx, "stack": "native (mjlab / MuJoCo-Warp)",
       "tilt_pitch_deg": args.tilt_pitch_deg, "tilt_roll_deg": args.tilt_roll_deg, "friction": args.friction,
       "frames_played": n, "frames_total": T, "success": n >= T - 1,
       "terminated": bool(rec["term"][-1]) if rec["term"] else None, "failed": bool(env.failed_eval[0]),
       "joint_err_rad": round(float(np.abs(q - rq).mean()), 5),
       "ankle_err_rad": round(float(np.abs(q[:, [4, 5, 10, 11]] - rq[:, [4, 5, 10, 11]]).mean()), 5),
       "pitch_rel_mean_deg": round(float(np.degrees((pitch - pitch_ref).mean())), 3),
       "drift_end_fwd_cm": round(float(((rp[-1, :2] - rrp[-1, :2]) * fwd[0]).sum() * 100), 2),
       "drift_end_norm_cm": round(float(np.linalg.norm(rp[-1, :2] - rrp[-1, :2]) * 100), 2),
       "vel_bias_fwd_cms": round(float((((v - v_ref) * fwd).sum(1)).mean() * 100), 2),
       "min_base_z": round(float(rp[:, 2].min()), 4)}
np.savez(args.out, **rec)
json.dump(res, open(str(args.out)[:-4] + ".json", "w"), indent=1)
print(json.dumps(res), flush=True)
