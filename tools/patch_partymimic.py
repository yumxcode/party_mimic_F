#!/usr/bin/env python3
"""Apply the F1 additions to a fresh PartyMimic checkout (in place).

Edits (all backward compatible):
  1. RobotSpec gains ``feet_bodies: tuple[str, ...] = ()`` — the foot bodies for the contact
     reward / reference contact. F1's leg links are called ``left_ankle_roll`` (no _link suffix),
     so train.py's hardcoded ``("left_ankle_roll_link", "right_ankle_roll_link")`` would leave
     FEET empty and trip the ``--contact_reward`` assertion.
  2. train.py takes _FEET from ``robot.feet_bodies`` when the robot defines it.
  3. env.py: the SimulationCfg's CUDA-graph switch (if the field exists) is turned off.
  4. train.py: ``PM_F1_EAGER_COLLECT=1`` keeps the collection step eager (no collection CUDA graph).
     Only used as a fallback: the gradmotion 4090D hosts have a CUDA driver < 12.4, where MuJoCo-Warp's
     conditional solver loop cannot be captured; the primary fix is ``graph_conditional=False`` in
     mujoco_warp (see scripts/f1_train.py), which makes the solver loop capturable as plain nodes.

Everything else (src/partymimic/f1, assets/f1, data/motions/f1) is copied in by the bootstrap.
"""
from __future__ import annotations

import sys
from pathlib import Path


def patch(path: Path, old: str, new: str, marker: str | None = None) -> None:
    """Replace ``old`` with ``new`` once; ``marker`` (default: first line of ``new``) identifies an
    already applied patch."""
    s = path.read_text()
    if marker is not None:
        if marker in s:  # an explicit marker is unique to the patched text
            print(f"[patch] already applied: {path.name}")
            return
    else:
        marker = new.strip().splitlines()[0].strip()
        if marker in s and old not in s:
            print(f"[patch] already applied: {path.name}")
            return
    assert old in s, f"anchor not found in {path}:\n{old}"
    path.write_text(s.replace(old, new, 1))
    print(f"[patch] ok: {path.name}")


def patch_sensing_stateless_imu(repo: Path) -> None:
    """Stateless IMU mounting tilt and gyro bias for the policy observation (F1 sim2real DR).

    The training stack runs the collection step as a CUDA graph and train.py asserts that the sensing
    chain is stateless (no IMU filters, no delays). PartyMimic's ``SensingCfg`` therefore has no way to
    randomize an IMU mounting tilt / gyro bias. This patch adds two stateless fields, sampled per
    episode into xi and applied in ``ObsPipeline.raw_obs``:
        R_att = R @ so3_exp([tilt_roll, tilt_pitch, 0]),  ang_vel = R_att^T w + gyro_bias.
    No filter state, so the CUDA-graph assert still passes and the world model sees the same xi."""
    sensing = repo / "src" / "partymimic" / "sensing.py"
    dr = repo / "src" / "partymimic" / "dr.py"

    patch(sensing,
          '''    imu: ImuCfg | None = None
    joint_vel_filter: JointVelFilterCfg | None = None''',
          '''    imu: ImuCfg | None = None
    joint_vel_filter: JointVelFilterCfg | None = None
    imu_tilt: float = 0.0
    """Stateless mounting roll/pitch half-range (rad), per episode (CUDA-graph safe; no filter chain)."""
    gyro_bias: float = 0.0
    """Stateless per-axis gyro bias half-range (rad/s), per episode."""''',
          marker="imu_tilt: float = 0.0")

    patch(sensing,
          '''        else:
            R_att = R
            ang_vel = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)''',
          '''        else:
            R_att = R
            if self.cfg.imu_tilt > 0:  # F1 stateless IMU mounting tilt
                rp = self.layout.get(xi, "imu_tilt")
                tilt = so3_exp(torch.cat((rp, torch.zeros_like(rp[..., :1])), -1))
                R_att = R @ tilt
            ang_vel = (R_att.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
            if self.cfg.gyro_bias > 0:  # F1 stateless gyro bias
                ang_vel = ang_vel + self.layout.get(xi, "gyro_bias")''',
          marker="F1 stateless IMU mounting tilt")

    patch(dr,
          '''        if s.imu is not None:
            add("imu_tilt", [0.0, 0.0], [max(s.imu.tilt, 1e-6)] * 2)
            add("gyro_bias", [0.0] * 3, [max(s.imu.gyro_bias, 1e-6)] * 3)''',
          '''        if s.imu is not None or s.imu_tilt > 0 or s.gyro_bias > 0:
            tilt = s.imu.tilt if s.imu is not None else s.imu_tilt
            bias = s.imu.gyro_bias if s.imu is not None else s.gyro_bias
            add("imu_tilt", [0.0, 0.0], [max(tilt, 1e-6)] * 2)
            add("gyro_bias", [0.0] * 3, [max(bias, 1e-6)] * 3)''',
          marker="s.imu_tilt > 0 or s.gyro_bias > 0")

    patch(dr,
          '''        if s.imu is not None:
            xi[env_ids, L.slices["imu_tilt"]] = torch.empty(n, 2, device=dev).uniform_(-s.imu.tilt, s.imu.tilt)
            xi[env_ids, L.slices["gyro_bias"]] = torch.empty(n, 3, device=dev).uniform_(-s.imu.gyro_bias, s.imu.gyro_bias)''',
          '''        if s.imu is not None or s.imu_tilt > 0 or s.gyro_bias > 0:
            tilt = s.imu.tilt if s.imu is not None else s.imu_tilt
            bias = s.imu.gyro_bias if s.imu is not None else s.gyro_bias
            xi[env_ids, L.slices["imu_tilt"]] = torch.empty(n, 2, device=dev).uniform_(-tilt, tilt)
            xi[env_ids, L.slices["gyro_bias"]] = torch.empty(n, 3, device=dev).uniform_(-bias, bias)''',
          marker='xi[env_ids, L.slices["imu_tilt"]] = torch.empty(n, 2, device=dev).uniform_(-tilt, tilt)')


def patch_mirror_simcontext(repo: Path) -> None:
    """Teach the world-model mirror the sim-context entries added by the F1 DR profile.

    Upstream Mirror only knows friction / joint_offset / com / payload / terrain. The dr_v1 profile adds
    com_mass, link_mass, kp, kd, armature, damping, solref, imu_tilt and gyro_bias; without a mirror rule
    the world-model augmentation asserts at startup. Scalars are invariant, per-joint scalars use the
    left/right permutation without a sign, link_mass uses the body permutation, imu_tilt flips roll and
    gyro_bias transforms as a pseudo-vector (-x, +y, -z)."""
    mirror = repo / "src" / "partymimic" / "mirror.py"
    patch(mirror,
          '''    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str):
        names = list(robot.joint_names)''',
          '''    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str, link_bodies: list[str] | None = None):
        names = list(robot.joint_names)
        self.link_perm = None
        if link_bodies:
            partners = [b.replace("left_", "@").replace("right_", "left_").replace("@", "right_") for b in link_bodies]
            self.link_perm = torch.tensor([link_bodies.index(p) if p in link_bodies else i for i, p in enumerate(partners)],
                                          device=device)''',
          marker="link_bodies: list[str] | None = None")

    patch(mirror,
          '''        unknown = set(xi_slices) - {"friction", "joint_offset", "com", "payload", "terrain"}''',
          '''        known = {"friction", "joint_offset", "com", "payload", "terrain", "com_mass", "link_mass", "kp", "kd",
                 "armature", "damping", "solref", "imu_tilt", "gyro_bias"}
        unknown = set(xi_slices) - known''',
          marker='known = {"friction", "joint_offset", "com", "payload", "terrain", "com_mass"')

    patch(mirror,
          '''        if "terrain" in self.xi_slices:
            out[..., self.xi_slices["terrain"]] = terrain.mirror(xi[..., self.xi_slices["terrain"]])
        return out''',
          '''        if "terrain" in self.xi_slices:
            out[..., self.xi_slices["terrain"]] = terrain.mirror(xi[..., self.xi_slices["terrain"]])
        # F1 DR entries: per-joint scalars take the left/right permutation without a sign; scalars are invariant
        for name in ("kp", "kd", "armature", "damping"):
            if name in self.xi_slices:
                out[..., self.xi_slices[name]] = xi[..., self.xi_slices[name]][..., self.perm]
        if "link_mass" in self.xi_slices and self.link_perm is not None:
            out[..., self.xi_slices["link_mass"]] = xi[..., self.xi_slices["link_mass"]][..., self.link_perm]
        if "imu_tilt" in self.xi_slices:
            s = self.xi_slices["imu_tilt"]
            out[..., s] = torch.stack((-xi[..., s.start], xi[..., s.start + 1]), -1)
        if "gyro_bias" in self.xi_slices:
            s = self.xi_slices["gyro_bias"]
            out[..., s] = torch.stack((-xi[..., s.start], xi[..., s.start + 1], -xi[..., s.start + 2]), -1)
        return out''',
          marker="F1 DR entries")

    patch(repo / "src" / "partymimic" / "train.py",
          "mirror = Mirror(robot, layout.slices, dev) if args.wm_mirror > 0 else None",
          "mirror = Mirror(robot, layout.slices, dev, layout.link_bodies) if args.wm_mirror > 0 else None",
          marker="Mirror(robot, layout.slices, dev, layout.link_bodies)")


def patch_pd_readback(repo: Path) -> None:
    """Read the randomized PD gains back from the model for BuiltinPositionActuator.

    PartyMimic's readback assumes mjlab's PDActuator (``act.stiffness`` / ``act.default_stiffness``);
    the F1 entity uses BuiltinPositionActuator, whose gains live in ``actuator_gainprm`` /
    ``actuator_biasprm`` (exactly what mjlab's dr.pd_gains writes). Read those instead, so the world
    model / critic still see the applied kp/kd scales in xi."""
    dr = repo / "src" / "partymimic" / "dr.py"
    patch(dr,
          '''        self.dof_ids = ent.indexing.joint_v_adr''',
          '''        self.dof_ids = ent.indexing.joint_v_adr
        self.ctrl_ids = torch.cat([a.global_ctrl_ids for a in ent.actuators]) if c.pd_gain_scale else None''',
          marker="self.ctrl_ids = torch.cat([a.global_ctrl_ids for a in ent.actuators])")

    patch(dr,
          '''        if c.pd_gain_scale:
            kp = torch.ones(n, self.J, device=dev)
            kd = torch.ones(n, self.J, device=dev)
            for act in env.robot.actuators:
                kp[:, act.target_ids] = act.stiffness[env_ids] / act.default_stiffness[env_ids]
                kd[:, act.target_ids] = act.damping[env_ids] / act.default_damping[env_ids]
            xi[env_ids, L.slices["kp"]], xi[env_ids, L.slices["kd"]] = kp, kd''',
          '''        if c.pd_gain_scale:
            ids = self.ctrl_ids
            g = sim.model.actuator_gainprm[env_ids[:, None], ids, 0]
            b = sim.model.actuator_biasprm[env_ids[:, None], ids, :]
            dg = sim.get_default_field("actuator_gainprm")[ids, 0]
            db = sim.get_default_field("actuator_biasprm")[ids, :]
            kp = g / dg
            kd = (-b[..., 2]) / (-db[:, 2])
            xi[env_ids, L.slices["kp"]], xi[env_ids, L.slices["kd"]] = kp, kd''',
          marker="ids = self.ctrl_ids")


def patch_reset_terms(repo: Path) -> None:
    """Move the episode reset out of the collection CUDA graph so the per-episode DR terms work.

    Upstream ``_collect_core`` calls ``env.step_tail_masked`` (a fixed-size, graph-capturable reset) and
    ``reset_masked`` asserts that there are no per-episode mjlab randomization terms. The F1 dr_v1 profile
    has PD gains / armature / damping / solref / mass terms, so the reset must go through
    ``env.step_tail`` (host-side ids -> ``reset(ids)`` -> ``randomizer.reset`` with every term). The
    physics/policy step stays captured; only the (rare) episode ends run eagerly after the replay."""
    train = repo / "src" / "partymimic" / "train.py"

    patch(train,
          '''    out = env.step_tail_masked(out)  # writes f, ep_step, a_prev in place
    n = out["n_done"]
    nan = torch.full((), float("nan"), device=dev)
    core.update(ep_len=torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan),
                ep_ret=torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan),
                term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip
    return core''',
          '''    return core  # F1: episode ends run in _episode_end (outside the collection graph)''',
          marker="F1: episode ends run in _episode_end")

    if "def _episode_end" not in train.read_text():
        patch(train,
              '''@torch.no_grad()
def collect_graphed_step():''',
              '''@torch.no_grad()
def _episode_end(core: dict) -> dict:
    """F1: episode ends outside the collection graph (host-side ids, full reset(ids)); the per-episode
    mjlab randomization terms are re-applied by DomainRandomizer.reset."""
    out = env.step_tail({"done": core["done"], "term": core["term"], "f": core["f"]})
    CG["f"].copy_(env.f), CG["ep_step"].copy_(env.ep_step), CG["a_prev"].copy_(env.a_prev)
    env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    dw = out["done"].float()
    n = dw.sum()
    nan = torch.full((), float("nan"), device=dev)
    # core carries r_mean / done / term / f from _collect_core
    if "ep_len" in out:
        core.update(ep_len=out["ep_len"].sum() / n.clamp(min=1), ep_ret=out["ep_ret_norm"].sum() / n.clamp(min=1),
                    term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip
    else:
        core.update(ep_len=nan, ep_ret=nan, term_sum=out["term"].float().sum(), done_sum=n)
    return core


@torch.no_grad()
def collect_graphed_step():''',
              marker="def _episode_end(core: dict) -> dict:")

    patch(train,
          '    out = env.step_tail(out)\n',
          '    out = env.step_tail({"done": core["done"], "term": core["term"], "f": core["f"]})\n',
          marker='step_tail({"done"')

    patch(train,
          '    core = {"done": out["done"], "term": out["term"], "f": out["f"], "r_mean": out["r"].mean() / 0.1}\n',
          '    # core carries r_mean / done / term / f from _collect_core\n',
          marker='core carries r_mean')

    patch(train,
          '''    core.update(ep_len=torch.where(n > 0, out["ep_len"].sum() / n.clamp(min=1), nan),
                ep_ret=torch.where(n > 0, out["ep_ret_norm"].sum() / n.clamp(min=1), nan),
                term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip''',
          '''    if "ep_len" in out:
        core.update(ep_len=out["ep_len"].sum() / n.clamp(min=1), ep_ret=out["ep_ret_norm"].sum() / n.clamp(min=1),
                    term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip
    else:
        core.update(ep_len=nan, ep_ret=nan, term_sum=out["term"].float().sum(), done_sum=n)''',
          marker='if "ep_len" in out:')

    patch(train,
          '''    if CG["calls"] <= 3 or _F1_EAGER_COLLECT:  # warmup on the default stream; F1 fallback: always eager
        out = _collect_core()''',
          '''    if CG["calls"] <= 3 or _F1_EAGER_COLLECT:  # warmup on the default stream; F1 fallback: always eager
        out = _episode_end(_collect_core())''',
          marker="out = _episode_end(_collect_core())")

    patch(train,
          '''        CG["graph"].replay()  # the capture itself does not run the step
        out = CG["out"]
    else:
        CG["graph"].replay()
        out = CG["out"]''',
          '''        CG["graph"].replay()  # the capture itself does not run the step
        out = _episode_end(CG["out"])
    else:
        CG["graph"].replay()
        out = _episode_end(CG["out"])''',
          marker="out = _episode_end(CG[\"out\"])")


def patch_effort_dr(repo: Path) -> None:
    """Add a per-episode actuator force-range (torque-limit) scale to PartyMimic's DomainRandCfg.

    The task asks for torque-limit randomization; upstream has no such term. The scale is written to
    ``sim.model.actuator_forcerange`` and read back into xi (``effort`` slice) so the world model / critic
    see it. Requires the episode-end reset outside the collection graph (patch_reset_terms), because
    masked resets cannot re-apply per-episode model fields."""
    dr = repo / "src" / "partymimic" / "dr.py"
    patch(dr,
          '''    armature_range: tuple[float, float] | None = None
    damping_range: tuple[float, float] | None = None
    """Per-joint scale of the rotor armature / passive joint damping, per episode."""''',
          '''    armature_range: tuple[float, float] | None = None
    damping_range: tuple[float, float] | None = None
    """Per-joint scale of the rotor armature / passive joint damping, per episode."""
    effort_scale_range: tuple[float, float] | None = None
    """Per-joint scale of the actuator force range (torque limit), per episode."""''',
          marker="effort_scale_range: tuple[float, float] | None = None")

    patch(dr,
          '''        if c.damping_range is not None:
            add("damping", [sum(c.damping_range) / 2] * J, [(c.damping_range[1] - c.damping_range[0]) / 2] * J)''',
          '''        if c.damping_range is not None:
            add("damping", [sum(c.damping_range) / 2] * J, [(c.damping_range[1] - c.damping_range[0]) / 2] * J)
        if c.effort_scale_range is not None:
            add("effort", [sum(c.effort_scale_range) / 2] * J, [(c.effort_scale_range[1] - c.effort_scale_range[0]) / 2] * J)''',
          marker='add("effort"')

    patch(dr,
          '        self.ctrl_ids = torch.cat([a.global_ctrl_ids for a in ent.actuators]) if c.pd_gain_scale else None',
          '        self.ctrl_ids = torch.cat([a.global_ctrl_ids for a in ent.actuators])',
          marker='self.ctrl_ids = torch.cat([a.global_ctrl_ids for a in ent.actuators])\n')

    patch(dr,
          '''        if c.solref_geoms is not None:
            fields.add("geom_solref")''',
          '''        if c.solref_geoms is not None:
            fields.add("geom_solref")
        if c.effort_scale_range is not None:
            fields.add("actuator_forcerange")''',
          marker='fields.add("actuator_forcerange")')

    patch(dr,
          '''            xi[env_ids, L.slices["kp"]], xi[env_ids, L.slices["kd"]] = kp, kd''',
          '''            xi[env_ids, L.slices["kp"]], xi[env_ids, L.slices["kd"]] = kp, kd
        if c.effort_scale_range is not None:
            ids = self.ctrl_ids
            scale = torch.empty(n, self.J, device=dev).uniform_(*c.effort_scale_range)
            default = sim.get_default_field("actuator_forcerange")[ids, :]
            sim.model.actuator_forcerange[env_ids[:, None], ids, :] = default * scale.unsqueeze(-1)
            xi[env_ids, L.slices["effort"]] = scale''',
          marker='xi[env_ids, L.slices["effort"]] = scale')

    mirror = repo / "src" / "partymimic" / "mirror.py"
    patch(mirror,
          '''        known = {"friction", "joint_offset", "com", "payload", "terrain", "com_mass", "link_mass", "kp", "kd",
                 "armature", "damping", "solref", "imu_tilt", "gyro_bias"}''',
          '''        known = {"friction", "joint_offset", "com", "payload", "terrain", "com_mass", "link_mass", "kp", "kd",
                 "armature", "damping", "effort", "solref", "imu_tilt", "gyro_bias"}''',
          marker='"armature", "damping", "effort"')
    patch(mirror,
          '        for name in ("kp", "kd", "armature", "damping"):',
          '        for name in ("kp", "kd", "armature", "damping", "effort"):',
          marker='("kp", "kd", "armature", "damping", "effort")')


def patch_torso_payload(repo: Path) -> None:
    """Add a torso payload (mass x fore-aft position) DR term to PartyMimic's DomainRandCfg.

    The payload mass is added to ``torso_payload_body`` and the body CoM is moved to the payload point
    (``body_ipos_new = (m_body * ipos_body + m_payload * p_payload) / (m_body + m_payload)``). This
    shifts the whole-body CoM by ``m_payload * (p_payload - p_body_com) / (M + m_payload)``; with
    m_payload <= 6 kg and |p_payload| <= 0.21 m on lumbar_pitch_link (6.057 kg), the whole-body CoM
    covers about +-3.3 cm. The effective mass/position is written into xi (``torso_payload`` slice) so
    the world model / critic see it, and is read back from the model after each episode reset."""
    dr = repo / "src" / "partymimic" / "dr.py"
    patch(dr,
          '''    effort_scale_range: tuple[float, float] | None = None
    """Per-joint scale of the actuator force range (torque limit), per episode."""''',
          '''    effort_scale_range: tuple[float, float] | None = None
    """Per-joint scale of the actuator force range (torque limit), per episode."""
    torso_payload: float = 0.0
    """Max point mass (kg) added to ``torso_payload_body`` at a random fore-aft position, per episode:
    none with probability ``torso_payload_p0``, else uniform in [0, torso_payload]."""
    torso_payload_p0: float = 0.25
    torso_payload_body: str = "lumbar_pitch_link"
    torso_payload_pos: tuple[float, float] = (-0.21, 0.21)
    """Fore-aft half-range (m) of the payload position in the body frame (local x)."""''',
          marker="torso_payload: float = 0.0")

    patch(dr,
          '''        if c.wrist_payload > 0:
            add("payload", [c.wrist_payload / 2] * 2, [c.wrist_payload / 2] * 2)  # left, right wrist (kg)''',
          '''        if c.wrist_payload > 0:
            add("payload", [c.wrist_payload / 2] * 2, [c.wrist_payload / 2] * 2)  # left, right wrist (kg)
        if c.torso_payload > 0:
            add("torso_payload", [c.torso_payload / 2, 0.0], [c.torso_payload / 2, max(c.torso_payload_pos[1], 1e-6)])''',
          marker='add("torso_payload"')

    patch(dr,
          '''        self.com_body_id = ent.indexing.body_ids[ent.find_bodies(robot.com_body)[0][0]]''',
          '''        self.com_body_id = ent.indexing.body_ids[ent.find_bodies(robot.com_body)[0][0]]
        self.torso_payload_id = (ent.indexing.body_ids[ent.find_bodies(c.torso_payload_body)[0][0]]
                                 if c.torso_payload > 0 else None)''',
          marker="self.torso_payload_id")

    patch(dr,
          '''        if c.wrist_payload > 0:
            wn = [n for n in robot.tracked_bodies if "_wrist_" in n]
            wn = [next(n for n in wn if n.startswith(s)) for s in ("left", "right")]
            self.wrist_body_ids = ent.indexing.body_ids[[ent.body_names.index(n) for n in wn]]
            fields.add("body_mass")''',
          '''        if c.wrist_payload > 0:
            wn = [n for n in robot.tracked_bodies if "_wrist_" in n]
            wn = [next(n for n in wn if n.startswith(s)) for s in ("left", "right")]
            self.wrist_body_ids = ent.indexing.body_ids[[ent.body_names.index(n) for n in wn]]
            fields.add("body_mass")
        if c.torso_payload > 0:
            fields.add("body_mass")
            fields.add("body_ipos")''',
          marker='if c.torso_payload > 0:\n            fields.add("body_mass")')

    patch(dr,
          '''            xi[:, self.layout.slices["payload"]] = kg
            b = self.wrist_body_ids
            sim.model.body_mass[:, b] = sim.get_default_field("body_mass")[b] + kg
            sim.recompute_constants(RecomputeLevel.set_const)''',
          '''            xi[:, self.layout.slices["payload"]] = kg
            b = self.wrist_body_ids
            sim.model.body_mass[:, b] = sim.get_default_field("body_mass")[b] + kg
            sim.recompute_constants(RecomputeLevel.set_const)
        if c.torso_payload > 0:
            b = self.torso_payload_id
            xi[:, self.layout.slices["torso_payload"]] = 0.0
            sim.model.body_mass[:, b] = sim.get_default_field("body_mass")[b]
            sim.model.body_ipos[:, b] = sim.get_default_field("body_ipos")[b]''',
          marker='xi[:, self.layout.slices["torso_payload"]] = 0.0')

    patch(dr,
          '''        if c.com_mass_range is not None:
            b = self.com_body_id
            xi[env_ids, L.slices["com_mass"]] = (sim.model.body_mass[env_ids, b] / sim.get_default_field("body_mass")[b]).unsqueeze(-1)
            xi[env_ids, L.slices["com"]] = sim.model.body_ipos[env_ids, b] - sim.get_default_field("body_ipos")[b]''',
          '''        if c.com_mass_range is not None:
            b = self.com_body_id
            xi[env_ids, L.slices["com_mass"]] = (sim.model.body_mass[env_ids, b] / sim.get_default_field("body_mass")[b]).unsqueeze(-1)
            xi[env_ids, L.slices["com"]] = sim.model.body_ipos[env_ids, b] - sim.get_default_field("body_ipos")[b]
        if c.torso_payload > 0:
            b = self.torso_payload_id
            m0 = sim.get_default_field("body_mass")[b]
            p0 = sim.get_default_field("body_ipos")[b]
            kg = torch.rand(n, device=dev) * c.torso_payload * (torch.rand(n, device=dev) >= c.torso_payload_p0)
            x = torch.empty(n, device=dev).uniform_(*c.torso_payload_pos)
            p = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], -1)
            m_new = m0 + kg
            sim.model.body_mass[env_ids, b] = m_new
            sim.model.body_ipos[env_ids, b] = (m0 * p0 + kg.unsqueeze(-1) * p) / m_new.unsqueeze(-1)
            xi[env_ids, L.slices["torso_payload"]] = torch.stack([kg, x], -1)
            sim.recompute_constants(RecomputeLevel.set_const)''',
          marker='xi[env_ids, L.slices["torso_payload"]]')

    mirror = repo / "src" / "partymimic" / "mirror.py"
    patch(mirror,
          '''        known = {"friction", "joint_offset", "com", "payload", "terrain", "com_mass", "link_mass", "kp", "kd",
                 "armature", "damping", "effort", "solref", "imu_tilt", "gyro_bias"}''',
          '''        known = {"friction", "joint_offset", "com", "payload", "terrain", "com_mass", "link_mass", "kp", "kd",
                 "armature", "damping", "effort", "solref", "imu_tilt", "gyro_bias", "torso_payload"}''',
          marker='"torso_payload"}')


def patch_stateful_eager(repo: Path) -> None:
    """Allow stateful sensing (filters, 0/1-step observation delays) when PM_F1_EAGER_COLLECT=1.

    Upstream asserts ``not pipe.stateful`` because the collection step is a CUDA graph. With eager
    collection (PM_F1_EAGER_COLLECT=1) the chain runs on the default stream, so the assert is skipped."""
    train = repo / "src" / "partymimic" / "train.py"
    patch(train,
          'assert not pipe.stateful, f"{args.robot}: stateful sensing (filters, delays) is not supported"',
          'if os.environ.get("PM_F1_EAGER_COLLECT", "0") != "1":  # F1: eager collection allows stateful sensing\n'
          '    assert not pipe.stateful, f"{args.robot}: stateful sensing (filters, delays) is not supported"',
          marker="F1: eager collection allows stateful sensing")


def main(repo: Path) -> None:
    src = repo / "src" / "partymimic"

    patch(src / "robot.py",
          '''    mirror_sign: tuple[float, ...] | None = None
    """Sign of each joint under the left-right mirror (joint_names order); None: flip roll and yaw joints (G1 axes)."""''',
          '''    mirror_sign: tuple[float, ...] | None = None
    """Sign of each joint under the left-right mirror (joint_names order); None: flip roll and yaw joints (G1 axes)."""
    feet_bodies: tuple[str, ...] = ()
    """Ankle-roll bodies for the contact reward and the reference foot contact; empty: G1 names."""''',
          marker="feet_bodies: tuple[str, ...] = ()")

    patch(repo / "src" / "partymimic" / "train.py",
          '''_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FEET = [robot.tracked_bodies.index(b) for b in _FEET] if all(b in robot.tracked_bodies for b in _FEET) else []''',
          '''_FEET = tuple(robot.feet_bodies) or ("left_ankle_roll_link", "right_ankle_roll_link")
FEET = [robot.tracked_bodies.index(b) for b in _FEET] if all(b in robot.tracked_bodies for b in _FEET) else []''')

    patch_collect_eager_switch(repo / "src" / "partymimic" / "train.py")
    patch_stateful_eager(repo)
    patch_sensing_stateless_imu(repo)
    patch_mirror_simcontext(repo)
    patch_pd_readback(repo)
    patch_reset_terms(repo)
    patch_effort_dr(repo)
    patch_torso_payload(repo)


def patch_collect_eager_switch(path: Path) -> None:
    """``PM_F1_EAGER_COLLECT=1``: never capture the collection step (the 3 warmup calls already run it
    eagerly, so this only keeps that path). Default 0: unchanged upstream behaviour."""
    s = path.read_text()
    if "_F1_EAGER_COLLECT" in s:
        print("[patch] already applied: train.py eager-collect switch")
        return
    old = 'CG = {"calls": 0}  # the collection step: static tensors and the graph'
    new = ('_F1_EAGER_COLLECT = os.environ.get("PM_F1_EAGER_COLLECT", "0") == "1"  # F1 fallback: no collection CUDA graph\n'
           'print(f"[f1] collection CUDA graph: {\'OFF (PM_F1_EAGER_COLLECT=1)\' if _F1_EAGER_COLLECT else \'on\'}", flush=True)\n'
           + old)
    assert old in s, "CG anchor not found"
    s = s.replace(old, new, 1)
    old2 = '''    if CG["calls"] <= 3:  # warmup on the default stream (Warp's own stream orders with it implicitly)
        out = _collect_core()'''
    new2 = '''    if CG["calls"] <= 3 or _F1_EAGER_COLLECT:  # warmup on the default stream; F1 fallback: always eager
        out = _collect_core()'''
    assert old2 in s, "collect_graphed_step warmup anchor not found"
    s = s.replace(old2, new2, 1)
    path.write_text(s)
    print("[patch] ok: train.py eager-collect switch")


def patch_env_cuda_graph(repo: Path) -> None:
    """The gradmotion 4090D hosts run a CUDA driver < 12.4, so MuJoCo-Warp's CUDA-graph capture with
    conditional nodes raises "Conditional graph nodes require CUDA driver 12.4+". Turn the graph capture
    off in make_sim (same physics, just no capture)."""
    path = repo / "src" / "partymimic" / "env.py"
    s = path.read_text()
    if "use_cuda_graph" in s and "_F1_NO_CUDA_GRAPH" in s:
        print("[patch] already applied: env.py cuda graph")
        return
    old = """def make_sim(robot: RobotSpec) -> SimulationCfg:
    return SimulationCfg("""
    new = """def make_sim(robot: RobotSpec) -> SimulationCfg:  # _F1_NO_CUDA_GRAPH
    import dataclasses as _dc
    cfg = SimulationCfg("""
    assert old in s, "make_sim anchor not found"
    s = s.replace(old, new, 1)
    # close the call and disable the graph capture
    old2 = """            ccd_iterations=35,
        ),
    )"""
    new2 = """            ccd_iterations=35,
        ),
    )
    fields = getattr(cfg, "__dataclass_fields__", {}) or {}
    print("[f1] SimulationCfg fields:", sorted(fields), flush=True)
    for name in ("use_cuda_graph", "cuda_graph", "capture_cuda_graph", "graph"):
        if name in fields:
            cfg = _dc.replace(cfg, **{name: False})
            print(f"[f1] disabled SimulationCfg.{name}", flush=True)
            break
    return cfg"""
    assert old2 in s, "SimulationCfg tail anchor not found"
    s = s.replace(old2, new2, 1)
    path.write_text(s)
    print("[patch] ok: env.py cuda graph")


if __name__ == "__main__":
    repo = Path(sys.argv[1]).resolve()
    main(repo)
    patch_env_cuda_graph(repo)
