#!/usr/bin/env python3
"""Refine one D2 F1 H10 actor with PPO on real, batched TrackingSim transitions."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import tempfile
import time
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-ckpt", type=Path, required=True, help="trusted D2 .pt with args and pi")
    p.add_argument("--motion-dir", type=Path, required=True, help="one shared flat-ground D2 clip library")
    p.add_argument("--out", type=Path, required=True, help="deterministic D2 policy checkpoint (.pt)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    p.add_argument("--iterations", type=int, default=100, help="0 validates/copies the actor without physics")
    p.add_argument("--num-envs", type=int, default=4096, help="simultaneous physics worlds, not a batch of serial runs")
    p.add_argument("--rollout-steps", type=int, default=24)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch-size", type=int, default=4096)
    p.add_argument("--actor-lr", type=float, default=1e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--init-std", type=float, default=0.15, help="per-joint exploration in D2 action units")
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.02, help="stop further actor epochs above this KL; 0 disables")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--max-episode-steps", type=int, default=500)
    p.add_argument("--critic-warmup", type=int, default=1, help="initial critic-only iterations")
    p.add_argument("--save-every", type=int, default=10, help="atomically update --out every N iterations; 0: final only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-randomize", action="store_true", help="nominal debugging: no DR, sensing or reset noise")
    p.add_argument("--compile-mdp", action="store_true", help="optionally compile fixed-batch tensor functions on CUDA")
    p.add_argument("--geometry-objective", action="store_true", help="experimental phase/sole/ankle reward on actual transitions")
    phase = p.add_mutually_exclusive_group()
    phase.add_argument("--reference-contact-phase", action="store_true",
                       help="add a zero-initialized goal-only contact-phase residual to a frozen H10 parent")
    phase.add_argument("--ground-height-phase", action="store_true",
                       help="experimental height-only residual on a frozen H10 parent (native 50 Hz only)")
    args = p.parse_args(argv)
    if args.out.resolve() == args.input_ckpt.resolve():
        p.error("--out must not overwrite --input-ckpt")
    for name in ("num_envs", "rollout_steps", "epochs", "minibatch_size", "max_episode_steps"):
        if getattr(args, name) < 1:
            p.error(f"{name} must be positive")
    if min(args.iterations, args.critic_warmup, args.save_every) < 0:
        p.error("iteration, warmup and save counts must be nonnegative")
    if args.iterations and args.rollout_steps * args.num_envs < 2:
        p.error("PPO needs at least two transitions per rollout")
    for name, lo, hi in (("init_std", 0.03, 0.5), ("clip", 1e-6, 1.0), ("gamma", 0.0, 0.999999),
                         ("lam", 0.0, 1.0), ("target_kl", 0.0, math.inf), ("actor_lr", 1e-12, math.inf),
                         ("critic_lr", 1e-12, math.inf)):
        x = getattr(args, name)
        if not math.isfinite(x) or not lo <= x <= hi:
            p.error(f"{name} must be finite and in [{lo}, {hi}]")
    return args


def gae(reward, value, final_value, timeout_value, done, term, gamma, lam):
    """All but final_value are [T,N]. Timeout values are from s1 *before* reset.

    D2 treats clip ends and the step cap as timeouts. Bootstrap on timeouts (using the last valid
    clip frame at clip ends), never on failure (including failure on the same step as a timeout).
    Neither kind of end passes the GAE trace into an auto-reset episode.
    """
    import torch

    live = ~done & ~term
    next_value = torch.cat((value[1:], final_value.unsqueeze(0)), dim=0)
    next_value = torch.where(live, next_value, torch.where(term, 0.0, timeout_value))
    delta = reward + gamma * next_value - value
    adv = torch.empty_like(delta)
    carry = torch.zeros_like(final_value)
    for t in range(len(reward) - 1, -1, -1):
        carry = delta[t] + gamma * lam * torch.where(live[t], carry, 0.0)
        adv[t] = carry
    return adv, adv + value


def history_step(hist, obs, fresh):
    import torch

    return torch.where(fresh[:, None, None], obs[:, None], torch.cat((hist[:, 1:], obs[:, None]), dim=1))


def gaussian_logp(raw, mean, log_std):
    return (-0.5 * ((raw - mean) * (-log_std).exp()).square() - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def gaussian_kl(old_mean, old_log_std, mean, log_std):
    """Analytic KL(old || new), summed across joints (on the latent, unclipped action)."""
    return (log_std - old_log_std + 0.5 * ((2 * (old_log_std - log_std)).exp()
            + ((old_mean - mean) * (-log_std).exp()).square() - 1)).sum(-1)


def physical_geometry_reward(env, state, frame, run_mask, dance_mask):
    """Bounded diagnostic shaping on actual post-step FK; reference clock unchanged."""
    import torch
    p, R, v, w, q, qd = state
    bp, bR, bv, bw = env.mdp.kin.forward(p, R, v, w, q, qd)
    rp, rR, rv, rw = env.motion.bodies(frame)
    feet = env.mdp.feet
    c = bp.new_tensor([[[-.0967,-.0395,-.0337],[.1071,-.0395,-.0337],[-.0967,.0365,-.0337],[.1071,.0365,-.0337]],
                       [[-.0967,-.0365,-.0337],[.1071,-.0365,-.0337],[-.0967,.0395,-.0337],[.1071,.0395,-.0337]]])
    def sole(p_, R_, v_, w_):
        d = (R_[..., feet, :, :].unsqueeze(-3) @ c[..., None]).squeeze(-1)
        z = p_[..., feet, 2, None] + d[..., 2] - .002
        u = v_[..., feet, :].unsqueeze(-2) + torch.linalg.cross(w_[..., feet, :].unsqueeze(-2).expand_as(d), d)
        return z, u
    z, u = sole(bp,bR,bv,bw)
    zr, ur = sole(rp,rR,rv,rw)
    ground, ref_ground = z.amin(-1), zr.amin(-1)
    support = (ref_ground < .03).float()
    isrun = run_mask[env.motion.clip_id[frame]]
    isdance = dance_mask[env.motion.clip_id[frame]]
    flight = isrun & (ref_ground > .03).all(-1)
    # A separate timing kernel addresses failure to lift the other foot during reference flight.
    lift = torch.exp(-((.035-ground).clamp_min(0)/.025).square().mean(-1))
    shape = torch.exp(-((z-zr)/.035).square().mean((-1,-2)))
    # Only near-ground reference corners contribute to the quiet-contact objective.
    weight = torch.sigmoid((.015-zr)/.006)
    slip = (u[...,:2].square().sum(-1)*weight).sum(-1)/weight.sum(-1).clamp_min(1.)
    quiet = (support*torch.exp(-slip/.15**2)).mean(-1)
    # Dance wants support-plane flatness, not just reference ankle-center height.
    flat = torch.exp(-((z.amax(-1)-z.amin(-1))/.025).square())
    flat = (flat*support).mean(-1)*isdance.float()
    cpl = torch.stack([q[..., ip]+s*.68*q[..., ir] for ip,ir in ((4,5),(10,11)) for s in (1,-1)],-1)
    penalty = (((cpl-.54).clamp_min(0)+(-.50-cpl).clamp_min(0))/.025).square().sum(-1).clamp_max(4)
    speed = torch.exp(-((v[...,:2]-env.motion.root_v[frame,...,:2])/.3).square().mean(-1))
    return .02*(1.0*shape + 1.0*quiet + 1.0*flat + 1.5*flight.float()*lift + .5*speed - .5*penalty)


class Collector:
    def __init__(self, env, actor, critic, log_std, args, abi, unflatten_state):
        import torch

        self.env, self.actor, self.critic, self.log_std, self.args = env, actor, critic, log_std, args
        self.unflatten = unflatten_state
        self.k = abi.K
        self.geometry_objective = getattr(args, "geometry_objective", False)
        if self.geometry_objective:
            self.run_mask = torch.tensor([Path(n).name.startswith("run__") for n in env.motion.names], device=env.device)
            self.dance_mask = torch.tensor([Path(n).name.startswith("charleston") for n in env.motion.names], device=env.device)
            if not self.run_mask.any() or not self.dance_mask.any():
                raise ValueError("geometry objective requires both running and Charleston in the training library")
        self.goal = env.motion.goal
        self.features = env.mdp.critic_features
        self.goal_batch, self.features_batch = self.goal, self.features
        if args.compile_mdp:
            self.goal_batch, self.features_batch = torch.compile(self.goal), torch.compile(self.features)
        self.hist = torch.zeros((env.num_envs, abi.H, abi.O), device=env.device)
        shape = (args.rollout_steps, env.num_envs)
        feature_dim = critic.norm.mean.numel() - abi.G
        self.buf = {key: torch.empty((*shape, *tail), device=env.device) for key, tail in (
            ("hist", (abi.H, abi.O)), ("goal", (abi.G,)), ("features", (feature_dim,)), ("raw", (abi.J,)),
            ("mean", (abi.J,)), ("logp", ()), ("v", ()), ("r", ()), ("timeout_v", ()))}
        self.buf.update({key: torch.empty(shape, device=env.device, dtype=torch.bool) for key in ("done", "term")})
        if getattr(actor, "requires_ref_root_z", False):
            self.buf["ref_root_z"] = torch.empty((*shape, 1), device=env.device, dtype=torch.float32)

    def collect(self):
        import torch

        env, b = self.env, self.buf
        with torch.no_grad():
            old_std = self.log_std.detach().clone()
            episode_stats = torch.zeros(3, device=env.device)  # sum length, sum normalized return, saturation count
            for t in range(self.args.rollout_steps):
                obs = env.observe()
                self.hist = history_step(self.hist, obs, env.ep_step == 0)
                f = env.f
                goal = self.goal_batch(f, self.k)
                feat = self.features_batch(env.state(), f, env.layout.normalize(env.xi))
                if "ref_root_z" in b:
                    # Advanced indexing snapshots the current reference frame, before either step mutates env.f.
                    ref_root_z = env.motion.root_p[f, 2:3]
                    b["ref_root_z"][t].copy_(ref_root_z)
                    mean = self.actor(self.hist, goal, ref_root_z)
                else:
                    mean = self.actor(self.hist, goal)
                raw = mean + old_std.exp() * torch.randn_like(mean)
                # PPO models the raw Gaussian action; clipping is a deterministic part of the environment map.
                # Never compute a Gaussian density at the clipped action (it has point masses at the bounds).
                act = raw.clamp(-20, 20)
                episode_stats[2] += (raw != act).sum()
                for key, x in (("hist", self.hist), ("goal", goal), ("features", feat), ("mean", mean), ("raw", raw),
                               ("logp", gaussian_logp(raw, mean, old_std)), ("v", self.critic(torch.cat((feat, goal), -1)))):
                    b[key][t].copy_(x)
                out = env.step_core(act)
                if self.geometry_objective:
                    f1 = out["f"]+1
                    bonus = physical_geometry_reward(env, self.unflatten(out["s1"]), f1, self.run_mask, self.dance_mask)
                    bonus = torch.where(out["term"], 0., bonus)
                    out["r"] = out["r"] + bonus
                for key in ("r", "done", "term"):
                    b[key][t].copy_(out[key])
                b["timeout_v"][t].zero_()
                ids = (out["done"] & ~out["term"]).nonzero(as_tuple=True)[0]
                if ids.numel():
                    f1 = out["f"][ids] + 1  # last valid frame for clip ends (inclusive)
                    xi = env.layout.normalize(out["xi"][ids])
                    feat1 = self.features(self.unflatten(out["s1"][ids]), f1, xi)
                    b["timeout_v"][t, ids] = self.critic(torch.cat((feat1, self.goal(f1, self.k)), -1))
                env.step_tail(out)  # mutates state and xi; only after capturing and valuing pre-reset s1
                if "ep_len" in out:
                    episode_stats[0] += out["ep_len"].sum()
                    episode_stats[1] += out["ep_ret_norm"].sum()

            feat = self.features_batch(env.state(), env.f, env.layout.normalize(env.xi))
            final = self.critic(torch.cat((feat, self.goal_batch(env.f, self.k)), -1))
            adv, target = gae(b["r"], b["v"], final, b["timeout_v"], b["done"], b["term"],
                              self.args.gamma, self.args.lam)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
            avg = episode_stats[:2] / b["done"].sum().clamp_min(1)
            stats = torch.stack((b["r"].mean(), b["term"].float().mean(), b["done"].sum(), *avg,
                                 episode_stats[2] / b["raw"].numel()))
            flat = {key: b[key].flatten(0, 1) for key in ("hist", "goal", "features", "mean", "raw", "logp")}
            if "ref_root_z" in b:
                flat["ref_root_z"] = b["ref_root_z"].flatten(0, 1)
            return flat, adv.flatten(), target.flatten(), old_std, stats


def optimize(actor, critic, log_std, opts, batch, adv, target, old_std, args, update_actor):
    import torch

    opt_pi, opt_v = opts
    n = target.numel()
    if not torch.isfinite(target).all() or not torch.isfinite(adv).all():
        raise RuntimeError("nonfinite PPO rollout targets; aborting without exporting this iteration")
    sums = torch.zeros(5, device=target.device)  # policy loss, clip share, actor samples, value loss, value samples
    kl = target.new_zeros(())
    allow_actor = update_actor

    def policy_at(idx, goal):
        extra = (batch["ref_root_z"][idx],) if "ref_root_z" in batch else ()
        return actor(batch["hist"][idx], goal, *extra)

    for _ in range(args.epochs):
        perm = torch.randperm(n, device=target.device)
        for idx in perm.split(args.minibatch_size):
            g = batch["goal"][idx]
            if allow_actor:
                mean = policy_at(idx, g)
                ratio = (gaussian_logp(batch["raw"][idx], mean, log_std) - batch["logp"][idx]).exp()
                clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
                loss = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
                opt_pi.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*actor.parameters(), log_std], 1.0, error_if_nonfinite=True)
                opt_pi.step()
                with torch.no_grad():
                    log_std.clamp_(math.log(0.03), math.log(0.5))
                    sums[0] += loss.detach() * idx.numel()
                    sums[1] += (ratio.detach() != clipped.detach()).sum()
                    sums[2] += idx.numel()
            v = critic(torch.cat((batch["features"][idx], g), -1))
            v_loss = (v - target[idx]).square().mean()
            opt_v.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
            opt_v.step()
            sums[3] += v_loss.detach() * idx.numel()
            sums[4] += idx.numel()
        if allow_actor:
            with torch.no_grad():
                # Check KL on a shuffled subset *after* the epoch to stop further policy passes.
                i = perm[:min(4096, n)]
                kl = gaussian_kl(batch["mean"][i], old_std, policy_at(i, batch["goal"][i]), log_std).mean()
                if not torch.isfinite(kl):
                    raise RuntimeError("nonfinite policy KL")
                if args.target_kl and kl.item() > args.target_kl:
                    allow_actor = False
    return torch.stack((sums[0] / sums[2].clamp_min(1), sums[1] / sums[2].clamp_min(1),
                        sums[3] / sums[4].clamp_min(1), kl, log_std.detach().exp().mean()))


def save_actor(path, actor, source, completed, steps, elapsed):
    import torch

    # Match D2's policy-only checkpoint; do not carry stale WM, critic, optimizers, or exploration into deployment.
    obj = {"pi": {k: v.detach().cpu() for k, v in actor.state_dict().items()}, "args": dict(source["args"]),
           "iteration": int(source.get("iteration") or 0) + completed, "wall_time": elapsed,
           "sim_steps": int(source.get("sim_steps") or 0) + steps, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / "actor.pt"
        torch.save(obj, staging)
        staging.replace(path)


def main(argv=None):
    args = parse_args(argv)
    import torch
    import f1_unified_stack as abi
    from f1_unified_export import PHASE_ARG, new_actor, training_api

    device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"unsupported or unavailable device {device}")
    if device.type == "cuda":
        device = torch.device("cuda", 0 if device.index is None else device.index)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    if args.compile_mdp and device.type != "cuda":
        raise ValueError("--compile-mdp is only supported on CUDA")
    torch.manual_seed(args.seed)
    # These must be set before D2 robot/MDP imports. Pin the deployment action and observation conventions.
    os.environ.update(PM_F1_ANKLE_SCALE_MULT="0.5", PM_F1_TILT_IN_OBS="1", PM_F1_ANKLE_DIAMOND_LIM="1")
    os.environ.setdefault("PM_F1_DR_PROFILE", "dr_v1_lite")
    ck = torch.load(args.input_ckpt, map_location="cpu", weights_only=False)  # trusted file only
    a = ck["args"]
    if abi.history_length(a.get("hist")) != abi.H:
        raise ValueError("this refiner only accepts the unchanged D2 H10 ABI")
    actor = new_actor(a).float().eval()
    actor.load_state_dict(ck["pi"], strict=True)
    names, _, _, default_q, scale = abi.tables()
    if actor.ref_off is not None:
        for actual, expected in zip((actor.ref_q0, actor.ref_alpha), (default_q, scale)):
            if not torch.allclose(actual, torch.as_tensor(expected, dtype=actual.dtype), rtol=1e-6, atol=1e-8):
                raise ValueError("checkpoint reference skip disagrees with the pinned D2 joint targets")
    # Keep only the metadata after strict-loading the deployed (not pi_live) weights.
    source = {k: ck[k] for k in ("args", "iteration", "sim_steps") if k in ck}
    del ck
    added_phase = False
    if args.reference_contact_phase or args.ground_height_phase:
        from f1_unified_phase import GroundHeightActor, PhaseActor, VERSION

        desired = abi.GROUND_PHASE if args.ground_height_phase else VERSION
        if a.get(PHASE_ARG) is None:
            actor = (GroundHeightActor if args.ground_height_phase else PhaseActor)(actor).eval()
            source["args"] = dict(a, **{PHASE_ARG: desired})
            added_phase = True
        elif a[PHASE_ARG] != desired:
            raise ValueError("cannot switch reference contact phase variants in a checkpoint")
    if not args.iterations:
        save_actor(args.out, actor, source, 0, 0, 0.0)
        operation = "Validated and wrapped" if added_phase else "Validated and copied"
        print(f"{operation} H10 actor to {args.out}; no simulated steps", flush=True)
        return

    from partymimic import rotations, terrain
    from partymimic.dr import XiLayout
    from partymimic.env import TrackingSim, make_sim
    from partymimic.kinematics import Kinematics
    from partymimic.motion import MotionLib
    from partymimic.robot import get_robot

    if not args.motion_dir.is_dir() or not any(args.motion_dir.glob("*.npz")):
        raise ValueError(f"no D2 .npz motions found in {args.motion_dir}")
    mdp_mod, networks = training_api()
    rotations.ELEMENTWISE = True
    terrain.enabled = False
    dev = str(device)
    robot = get_robot("f1")
    if robot.dr.push_interval_s is not None:
        robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, push_interval_s=None))
    wrist_payload = float(a.get("wrist_payload", 2.0))
    if wrist_payload > 0:
        robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, wrist_payload=wrist_payload,
                                                                  payload_p0=float(a.get("payload_p0", 0.25))))
    if tuple(robot.joint_names) != names or any(
            not torch.allclose(torch.tensor(actual), torch.tensor(expected, dtype=torch.float32))
            for actual, expected in ((robot.default_joint_pos_list(), default_q), (robot.action_scale_list(), scale))):
        raise RuntimeError("D2 simulator joint order or joint targets do not match H10 deployment")
    if abi.sha256(robot.mjcf_path) != abi.XML_SHA:
        raise RuntimeError("D2 simulator MJCF does not match the pinned hard-tendon deployment model")
    kin = Kinematics(robot, dev)
    if getattr(actor, "requires_ref_root_z", False):
        motion = MotionLib(sorted(map(str, args.motion_dir.glob("*.npz"))), kin, dev,
                           lambda path: abi.reference_samples(path, native_only=True), native_only=True)
    else:
        motion = MotionLib.from_dir(str(args.motion_dir), robot, kin, dev)
    motion.set_interface("joint", robot.tracked_bodies, "none")
    layout = XiLayout(robot, dev)
    base = mdp_mod.RewardCfg()
    s = float(a.get("std_scale", 0.35))
    # Match D2 train.py's simulator reward. No imagination-only contact term or F1 reward env overrides.
    reward = dataclasses.replace(base, body_pos_std=base.body_pos_std * s, body_ori_std=base.body_ori_std * s,
                                 root_pos_std=base.root_pos_std * s, root_ori_std=base.root_ori_std * s,
                                 w_wrist=float(a.get("wrist_kernel", 0.5)),
                                 wrist_std=base.body_pos_std * s * float(a.get("wrist_std_mult", 0.5)))
    mdp = mdp_mod.MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim,
                      robot.sensing, reward, xi_layout=layout)
    mdp.feet = [robot.tracked_bodies.index(n) for n in ("left_ankle_roll", "right_ankle_roll")]
    if (mdp.obs_dim, motion.goal_dim(abi.K), robot.num_joints) != (abi.O, abi.G, abi.J):
        raise RuntimeError("D2 TrackingSim does not match the required H10 observation/goal/action shapes")
    if args.compile_mdp:
        mdp.reward, mdp.termination, mdp.obs = map(torch.compile, (mdp.reward, mdp.termination, mdp.obs))
    env = TrackingSim(make_sim(robot), args.num_envs, robot, motion, mdp, dev, gamma=args.gamma,
                      max_episode_steps=args.max_episode_steps, reset_noise=not args.no_randomize,
                      randomize=not args.no_randomize, fail_reset=float(a.get("fail_reset", 0.3)),
                      div_k=min(int(a.get("div_k", 24)), motion.num_bins) if motion.num_bins > 1 else 0,
                      div_tau=float(a.get("div_tau", 0.0)))
    if not env.sim.use_cuda_graph and hasattr(env.sim.wp_model.opt, "graph_conditional"):
        # Eager Warp solver loop; equivalent physics without the conditional CUDA graph node requirement.
        env.sim.wp_model.opt.graph_conditional = False
    env.set_act_lag(*map(int, a.get("act_lag", "1,4").split(",")))
    if env.num_envs != args.num_envs or env.push_enabled:
        raise RuntimeError("unexpected simulator world count or root pushes")
    actor.to(device)
    critic = networks.Critic(mdp_mod.inv_dim(abi.J) + mdp.critic_extra + abi.G).to(device)
    with torch.no_grad():
        critic.net[-1].weight.zero_()
        critic.net[-1].bias.zero_()
    log_std = torch.nn.Parameter(torch.full((abi.J,), math.log(args.init_std), device=device))
    opt_kwargs = dict(eps=1e-5, fused=device.type == "cuda")
    opts = (torch.optim.Adam([*actor.parameters(), log_std], lr=args.actor_lr, **opt_kwargs),
            torch.optim.Adam(critic.parameters(), lr=args.critic_lr, **opt_kwargs))
    collector = Collector(env, actor, critic, log_std, args, abi, mdp_mod.unflatten_state)
    print(f"D2 F1 H10 PPO: {env.num_envs} simultaneous {dev} worlds, {len(motion.names)} clips, "
          f"DR={os.environ['PM_F1_DR_PROFILE'] if env.randomize else 'off'}, rollout={args.rollout_steps}", flush=True)
    start = time.perf_counter()
    for i in range(1, args.iterations + 1):
        batch, adv, target, old_std, stats = collector.collect()
        if i == 1:
            # Fit once, in chunks; initial critic outputs used for GAE are identically zero under either norm.
            for features, goal in zip(collector.buf["features"], collector.buf["goal"]):
                critic.norm.update(torch.cat((features, goal), -1))
        active = i > args.critic_warmup
        metrics = optimize(actor, critic, log_std, opts, batch, adv, target, old_std, args, active)
        steps = i * args.rollout_steps * args.num_envs
        keys = ("reward", "term_rate", "episodes", "ep_len", "ep_ret_norm", "act_saturation",
                "policy_loss", "clip_frac", "value_loss", "kl", "std")
        scalars = torch.cat((stats, metrics)).tolist()
        if not all(map(math.isfinite, scalars)):
            raise RuntimeError("nonfinite PPO metrics")
        elapsed = time.perf_counter() - start
        print(json.dumps(dict(zip(keys, scalars), iteration=i, ppo_sim_steps=steps, actor_updated=active,
                              steps_per_sec=steps / max(elapsed, 1e-6))), flush=True)
        if i == args.iterations or (args.save_every and i % args.save_every == 0):
            save_actor(args.out, actor, source, i, steps, elapsed)
    print(f"Wrote deterministic H10 checkpoint to {args.out}", flush=True)


if __name__ == "__main__":
    main()
