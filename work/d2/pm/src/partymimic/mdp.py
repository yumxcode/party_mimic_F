"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import terrain
from .kinematics import Kinematics
from .motion import CONTROL_DT, SPARSE5_ERR, MotionLib
import os

from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_exp, so3_log, yaw_mat
from .sensing import SensingCfg, obs_noise

_F1_TILT_IN_OBS = os.environ.get("PM_F1_TILT_IN_OBS", "0") == "1"  # F1 fix #2: stateless IMU tilt / gyro bias inside MDP.obs
_F1_ANKLE_DIAMOND_LIM = os.environ.get("PM_F1_ANKLE_DIAMOND_LIM", "1") == "1"  # F1: parallel-ankle diamond soft limit in r_lim


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_err_dim(interface: str = "joint", obs_err: str = "none") -> int:
    """Size of the decoder-only block at the end of the observation (--interface sparse5 / --obs_err kp: MDP.kp_err)."""
    return SPARSE5_ERR if interface == "sparse5" or obs_err == "kp" else 0


def obs_dim(J: int, interface: str = "joint", obs_err: str = "none") -> int:
    return J + J + 3 + 3 + J + 6 + obs_err_dim(interface, obs_err)


def obs_scale(J: int, interface: str = "joint", obs_err: str = "none") -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6),
         torch.ones(obs_err_dim(interface, obs_err)))  # fmt: skip
    )


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact (as in tools/eval_metrics.py)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    w_wrist: float = 0.0
    wrist_std: float = 0.05
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""
    w_root_xy: float = 0.0
    root_xy_std: float = 0.05
    """F1 (PM_F1_W_ROOT_XY): kernel w_root_xy exp(-|p_xy - rp_xy|^2 / root_xy_std^2) on the world-frame horizontal root
    position error; the body tracking re-anchors the reference to the robot's root, so drift is otherwise almost free."""
    w_foot_slip: float = 0.0
    """F1 (PM_F1_W_FOOT_SLIP, negative): penalty w_foot_slip * mean_feet(c_sim * |v_foot_xy|^2) on a sliding stance foot."""
    w_root_vxy: float = 0.0
    """F1 (PM_F1_W_ROOT_VXY, negative): penalty w_root_vxy * |v_xy - v_ref_xy|^2 on the world-frame horizontal root velocity
    error (the drift rate; unsaturated, unlike the position kernel)."""
    foot_slip_v0: float = 0.0
    """F1 (PM_F1_FOOT_SLIP_V0): if > 0, the slip penalty is w_foot_slip * c_sim * (|v_foot_xy| / v0)^2."""
    w_td_slip: float = 0.0
    """F1 (PM_F1_W_TD_SLIP, negative): touchdown-slip penalty w_td_slip * (1 - c_sim) * max(c_ref[f], c_ref[f+1]) *
    (|v_foot_xy| / td_slip_v0)^2 - horizontal speed of a foot still up while the reference has it down."""
    td_slip_v0: float = 0.3
    """F1 (PM_F1_TD_SLIP_V0): speed scale of the touchdown-slip penalty (m/s)."""
    w_swing_clear: float = 0.0
    """F1 (PM_F1_W_SWING_CLEAR, negative): swing-clearance penalty w_swing_clear * (1 - max(c_ref[f], c_ref[f+1])) *
    sigmoid((swing_clear_z - foot_z) / 0.01) - the foot must be above swing_clear_z while the reference swings."""
    swing_clear_z: float = 0.08
    """F1 (PM_F1_SWING_CLEAR_Z): foot height asked for during the reference's swing (m)."""


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg(), xi_layout=None):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.xi_layout, self.sensing = xi_layout, sensing  # F1: xi slices of the stateless IMU tilt / gyro bias
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.interface = motion.interface  # MotionLib.set_interface before the MDP is built
        self.obs_err = motion.obs_err
        self.obs_dim, self.xi_dim = obs_dim(J, self.interface, self.obs_err), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        if terrain.enabled:
            self.critic_extra += terrain.SCAN_DIM - terrain.XI_DIM
        self.obs_noise = obs_noise(sensing, J, self.interface, self.obs_err).to(dev)
        self.obs_scale = obs_scale(J, self.interface, self.obs_err).to(dev)
        self.wrists = [j for j, i in enumerate(kin.tracked_idx) if "_wrist_" in kin.body_names[i]]
        assert cfg.w_wrist == 0 or len(self.wrists) == 2, self.wrists
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        w_b = mv3(Rt, w)
        if _F1_TILT_IN_OBS and self.xi_layout is not None and "imu_tilt" in self.xi_layout.slices:
            # F1 fix #2: stateless IMU mounting tilt and gyro bias of xi (per episode), the formula of
            # ObsPipeline.raw_obs; MDP.obs is what the stateless collection, the imagination and the history rebuild use
            rp = self.xi_layout.get(xi, "imu_tilt")
            R_att = R @ so3_exp(torch.cat((rp, torch.zeros_like(rp[..., :1])), -1))
            Rt = R_att.transpose(-1, -2)
            g_b = -R_att[..., 2, :]
            w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1) + self.xi_layout.get(xi, "gyro_bias")
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        o = (q - self.default_q - dq0, qd, w_b, g_b, a_prev, rel)
        if self.interface == "sparse5" or self.obs_err == "kp":
            o += (self.kp_err(R, q - dq0, f),)
        return torch.cat(o, -1)

    def kp_err(self, R, q, f) -> torch.Tensor:
        """--interface sparse5 observation block: wrist / ankle position errors (4 x 3), their so3_log orientation errors
        (4 x 3) and the head orientation error (3) of the robot (forward kinematics of the joint positions q for the
        root attitude R) against reference frame f, each side relative to its own pelvis heading frame."""
        m, kp = self.motion, self.motion.kp[1:]  # head, wrists, ankles
        bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, kp)
        Ht = yaw_mat(m.root_R[f]).transpose(-1, -2).unsqueeze(-3)
        rp = mv3(Ht, m.kp_p[f][..., 1:, :] - m.root_p[f].unsqueeze(-2))
        rR = mm3(Ht, m.kp_R[f][..., 1:, :, :])
        e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
        return torch.cat(((bp - rp)[..., 1:, :].flatten(-2), e_R[..., 1:, :].flatten(-2), e_R[..., 0, :]), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        mbp, mbR, mbv, mbw = m.bodies(f)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), mbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((mbv - bv) ** 2).sum(-1).mean(-1)
        e_av = ((mbw - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        def track(c):
            return (
                torch.exp(-e_pos / c.body_pos_std**2)
                + torch.exp(-e_ori / c.body_ori_std**2)
                + torch.exp(-e_lv / c.body_linvel_std**2)
                + torch.exp(-e_av / c.body_angvel_std**2)
                + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
                + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
            )

        r_track = track(c)
        if c.w_root_xy > 0:  # F1: horizontal root position (drift) kernel
            r_track = r_track + c.w_root_xy * torch.exp(-((rp[..., :2] - p[..., :2]) ** 2).sum(-1) / c.root_xy_std**2)
        if c.w_wrist > 0:
            e_wr = ((ref_bp - bp)[..., self.wrists, :] ** 2).sum(-1).mean(-1)
            r_track = r_track + c.w_wrist * torch.exp(-e_wr / c.wrist_std**2)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        if _F1_ANKLE_DIAMOND_LIM and q.shape[-1] == 29:  # F1 parallel-ankle FK diamond soft limit: p +/- 0.68*r in [-0.50, +0.54]
            for _ip, _ir in ((4, 5), (10, 11)):
                _c1 = q[..., _ip] + 0.68 * q[..., _ir]
                _c2 = q[..., _ip] - 0.68 * q[..., _ir]
                r_lim = r_lim + (torch.relu(_c1 - 0.54) + torch.relu(-0.50 - _c1)
                                 + torch.relu(_c2 - 0.54) + torch.relu(-0.50 - _c2))
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if c.w_foot_slip != 0:  # F1: stance-foot sliding penalty (height-based contact indicator of the contact reward)
            fz = bp[..., self.feet, 2]
            if terrain.enabled:
                fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp[..., self.feet, 0], bp[..., self.feet, 1])
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            slip2 = (bv[..., self.feet, :2] ** 2).sum(-1)
            if c.foot_slip_v0 > 0:  # F1 v2: slip speed normalized by v0 (m/s): the penalty is O(|w|) at |v| = v0
                slip2 = slip2 / c.foot_slip_v0 ** 2
            r = r + c.w_foot_slip * (c_sim * slip2).mean(-1) * CONTROL_DT
        if c.w_root_vxy != 0:  # F1 v2: horizontal root velocity error (the drift rate)
            r = r + c.w_root_vxy * ((v[..., :2] - m.root_v[f][..., :2]) ** 2).sum(-1) * CONTROL_DT
        if c.w_td_slip != 0:  # F1 (fix #2): touchdown slip = swing-foot horizontal speed just before the reference touchdown
            fz = bp[..., self.feet, 2]
            if terrain.enabled:
                fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp[..., self.feet, 0], bp[..., self.feet, 1])
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)
            if rc is not None:
                f_next = torch.minimum(f + 1, m.clip_end[m.clip_id[f]])
                pre_td = (1 - c_sim) * torch.maximum(rc[f], rc[f_next])
                r = r + c.w_td_slip * (pre_td * (bv[..., self.feet, :2] ** 2).sum(-1) / c.td_slip_v0**2).mean(-1) * CONTROL_DT
        if c.w_swing_clear != 0:  # F1 (fix #2): swing clearance = the foot must be off the ground while the reference foot swings
            fz = bp[..., self.feet, 2]
            if terrain.enabled:
                fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp[..., self.feet, 0], bp[..., self.feet, 1])
            rc = getattr(m, "ref_contact", None)
            if rc is not None:
                f_next = torch.minimum(f + 1, m.clip_end[m.clip_id[f]])
                swing = 1 - torch.maximum(rc[f], rc[f_next])
                low = torch.sigmoid((c.swing_clear_z - fz) / 0.01)
                r = r + c.w_swing_clear * (swing * low).mean(-1) * CONTROL_DT
        if w_contact > 0:
            fz, rz = bp[..., self.feet, 2], mbp[..., self.feet, 2]
            if terrain.enabled:  # foot height above the terrain under it
                fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp[..., self.feet, 0], bp[..., self.feet, 1])
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact (set by the trainer), else the fixed 4.5 cm
            c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, terrain.with_scan(S, xi)), -1)
