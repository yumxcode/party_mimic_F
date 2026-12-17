"""Replay one clip from its first frame in PartyMimic's own simulator (mjlab / MuJoCo-Warp) with a constant IMU
tilt / gyro bias, observation noise / action lag (the training sensing chain) or physics perturbations — the
sim2sim probes of tools/f1_sim2real_metrics.py, run in the training stack to check the CPU MuJoCo replay.

Same loop as tools/f1_native_replay.py (eval_mode, history = first observation repeated, torch policy of the
checkpoint). The tilt / bias are written into the env's xi after the reset (eval_mode never resamples xi) and reach
the observation through MDP.obs, so PM_F1_TILT_IN_OBS=1 and the patched mdp.py are required. ``--success`` counts a
full clip: the last control step has no alive record (248 records for a 249-frame clip).

Run inside the PartyMimic checkout (ucloud):
  PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 PYTHONPATH=src .venv/bin/python \
      /workspace/party_mimic_F/tools/f1_native_replay_fix2.py --motion <clip>.npz --ckpt <last.pt> \
      --tilt_pitch_deg -0.5 [--noise] [--friction 0.4] [--com_offset_cm -2.6] [--randomize] --out <name>.npz
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from mjlab.managers.event_manager import RecomputeLevel

import partymimic.networks as networks
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.networks import Policy, policy_kwargs
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_quat

ap = argparse.ArgumentParser()
ap.add_argument("--robot", default="f1")
ap.add_argument("--motion", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tilt_pitch_deg", type=float, default=0.0)
ap.add_argument("--tilt_roll_deg", type=float, default=0.0)
ap.add_argument("--gyro_bias", type=float, default=0.0, help="per-axis gyro bias half-range (rad/s), seed 0")
ap.add_argument("--noise", action="store_true", help="training observation noise (the checkpoint's sensing config)")
ap.add_argument("--randomize", action="store_true",
                help="training sensing chain as in collection: observation noise + action command lag 1-2 substeps")
ap.add_argument("--friction", type=float, default=None, help="sliding friction of the foot and ground geoms")
ap.add_argument("--com_offset_cm", type=float, default=None,
                help="com_body (lumbar_pitch_link) local x CoM offset in cm (+ = forward); whole-body = 0.188 x")
ap.add_argument("--kp_scale", type=float, default=1.0)
ap.add_argument("--kd_scale", type=float, default=1.0)
ap.add_argument("--effort_scale", type=float, default=1.0)
ap.add_argument("--fp32", action="store_true",
                help="run the torch policy in fp32 instead of the training autocast dtype (the exported ONNX is fp32)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
assert os.environ.get("PM_F1_TILT_IN_OBS") == "1", "PM_F1_TILT_IN_OBS=1 is required (the tilt acts inside MDP.obs)"

dev = "cuda:0"
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
robot = get_robot(args.robot)
kin = Kinematics(robot, dev)
motion = MotionLib([args.motion], kin, dev, robot.load_motion)
ck = torch.load(args.ckpt, map_location=dev)
a_ = ck["args"]
motion.set_interface(a_.get("interface", "joint"), robot.tracked_bodies, a_.get("obs_err") or "none")
layout = XiLayout(robot, dev)
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, xi_layout=layout)
env = TrackingSim(make_sim(robot), 1, robot, motion, mdp, dev, eval_mode=True, randomize=False)
networks.AMP_DTYPE = None if args.fp32 else (torch.bfloat16 if a_.get("amp", "none") == "bf16" else None)
K, Hh = a_["goal_frames"], a_["hist"]
widths = lambda key, default: tuple(int(x) for x in a_.get(key, default).split(","))  # noqa: E731
pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=Hh,
            enc_hidden=widths("enc_hidden", "2048,1024,512,256"), dec_hidden=widths("dec_hidden", "2048,1024,512,256"),
            **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
pi.load_state_dict(ck["pi"])
pi.eval()

# ---- physics perturbations of this replay (eval_mode left the model at its defaults) ----
rnd = env.randomizer
sim = env.sim
if args.friction is not None:
    ids = torch.cat((rnd.friction_geoms, rnd.ground_geoms))
    sim.model.geom_friction[0, ids, 0] = args.friction
if args.com_offset_cm is not None:
    sim.model.body_ipos[0, rnd.com_body_id, 0] += args.com_offset_cm / 100.0
    sim.recompute_constants(RecomputeLevel.set_const)
if args.kp_scale != 1.0 or args.kd_scale != 1.0 or args.effort_scale != 1.0:
    ids = rnd.ctrl_ids
    sim.model.actuator_gainprm[0, ids, 0] *= args.kp_scale
    sim.model.actuator_biasprm[0, ids, 1] *= args.kp_scale
    sim.model.actuator_biasprm[0, ids, 2] *= args.kd_scale
    sim.model.actuator_forcerange[0, ids, :] *= args.effort_scale
if args.randomize:
    env.randomize = True  # collection sensing chain: observation noise in observe(), command lag in step_core()
    env.set_act_lag(1, 2)
print(f"checkpoint iteration {ck['iteration']}, clip {motion.names[0]} ({int(motion.clip_len[0])} frames), obs_dim {mdp.obs_dim}, "
      f"tilt roll/pitch {args.tilt_roll_deg}/{args.tilt_pitch_deg} deg, gyro bias {args.gyro_bias}, noise {args.noise}, "
      f"randomize {args.randomize}, friction {args.friction}, com_offset_cm {args.com_offset_cm}", flush=True)

env.done_eval[:] = False
env.failed_eval[:] = False
env.reset(torch.arange(1, device=dev), motion.clip_start.clone())
# the constant IMU mounting tilt and gyro bias of this replay (eval_mode never resamples xi)
sl = layout.slices
env.xi[0, sl["imu_tilt"]] = torch.tensor([np.radians(args.tilt_roll_deg), np.radians(args.tilt_pitch_deg)], device=dev)
if args.gyro_bias > 0:
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    env.xi[0, sl["gyro_bias"]] = (torch.rand(3, generator=g) * 2 - 1) * args.gyro_bias
tilt_now = env.xi[0, sl["imu_tilt"]].clone()

rec = {k: [] for k in ("root_p", "root_quat", "root_R", "q", "f", "alive", "term", "ref_root_p", "ref_root_R", "ref_q", "obs")}
with torch.no_grad():
    hist = None
    while not bool(env.done_eval.all()):
        S = env.state()
        o = env.observe()
        if args.noise:
            o = mdp.add_noise(o)
        g = motion.goal(env.f, K)
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        a = pi(hist, g)
        alive = ~env.done_eval.clone()
        rec["root_p"].append(S[0][0].cpu()), rec["root_quat"].append(mat_to_quat(S[1][0]).cpu()), rec["q"].append(S[4][0].cpu())
        rec["f"].append(int(env.f[0])), rec["alive"].append(bool(alive[0])), rec["obs"].append(o[0].cpu())
        rec["ref_root_p"].append(motion.root_p[env.f][0].cpu()), rec["ref_q"].append(motion.q[env.f][0].cpu())
        rec["root_R"].append(S[1][0].cpu()), rec["ref_root_R"].append(motion.root_R[env.f][0].cpu())
        out = env.step(a)
        rec["term"].append(bool(out["term"][0]))
        if not bool(alive[0]):
            break
        assert torch.equal(env.xi[0, sl["imu_tilt"]], tilt_now)
alive = np.array(rec["alive"])
n = int(alive.sum())
T = int(motion.clip_len[0])
q = np.stack(rec["q"])[:n]
rq = np.stack(rec["ref_q"])[:n]
rp = np.stack(rec["root_p"])[:n]
rrp = np.stack(rec["ref_root_p"])[:n]
# pitch = asin(-R[2, 0]) from the rotation matrices (the convention of tools/f1_sim2real_metrics.py)
Rm = np.stack(rec["root_R"])[:n]
Rr = np.stack(rec["ref_root_R"])[:n]
pitch = np.arcsin(np.clip(-Rm[:, 2, 0], -1, 1))
pitch_ref = np.arcsin(np.clip(-Rr[:, 2, 0], -1, 1))
yaw_ref = np.arctan2(Rr[:, 1, 0], Rr[:, 0, 0])
v = np.gradient(rp[:, :2], 0.02, axis=0)
v_ref = np.gradient(rrp[:, :2], 0.02, axis=0)
fwd = np.stack((np.cos(yaw_ref), np.sin(yaw_ref)), 1)
J = q.shape[1]
res = {"clip": motion.names[0], "ckpt": os.path.basename(os.path.dirname(args.ckpt)) + "/" + os.path.basename(args.ckpt),
       "tilt_pitch_deg": args.tilt_pitch_deg, "tilt_roll_deg": args.tilt_roll_deg, "gyro_bias": args.gyro_bias,
       "noise": args.noise, "randomize": args.randomize, "friction": args.friction, "com_offset_cm": args.com_offset_cm,
       "seed": args.seed, "frames_played": n, "frames_total": T, "success": n >= T - 1,
       "terminated": bool(rec["term"][-1]) if rec["term"] else None, "failed": bool(env.failed_eval[0]),
       "joint_err_rad": round(float(np.abs(q - rq).mean()), 5),
       "ankle_err_rad": round(float(np.abs(q[:, [4, 5, 10, 11]] - rq[:, [4, 5, 10, 11]]).mean()), 5),
       "pitch_rel_mean_deg": round(float(np.degrees((pitch - pitch_ref).mean())), 3),
       "drift_end_fwd_cm": round(float(((rp[-1, :2] - rrp[-1, :2]) * fwd[0]).sum() * 100), 2),
       "drift_end_norm_cm": round(float(np.linalg.norm(rp[-1, :2] - rrp[-1, :2]) * 100), 2),
       "vel_bias_fwd_cms": round(float((((v - v_ref) * fwd).sum(1)).mean() * 100), 2),
       "min_base_z": round(float(rp[:, 2].min()), 4),
       "obs_gravity_mean": [round(float(x), 4) for x in np.stack(rec["obs"])[:n, 2 * J + 3: 2 * J + 6].mean(0)]}
np.savez(args.out, **{k: np.array(v) for k, v in rec.items() if k != "obs"})
json.dump(res, open(str(args.out)[:-4] + ".json", "w"), indent=1)
print(json.dumps(res), flush=True)
