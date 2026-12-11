#!/usr/bin/env python3
"""F1 sim2real fix #2 (2026-12-11): reward terms for horizontal drift / stance-foot slip, and the IMU tilt / gyro-bias
DR made effective in the policy's observation.

Applied after tools/patch_partymimic.py on the PartyMimic checkout (8ee9894); idempotent. Training only: the
evaluation reward (``RewardCfg()`` defaults) keeps every new weight at 0 and evaluation runs without randomization,
so tools/evaluate.py and the acceptance tools are unchanged.

1) Reward terms (all read from the environment in train.py; 0 = off)
--------------------------------
PartyMimic's tracking reward re-anchors the reference bodies to the robot's root xy + yaw (BeyondMimic style), so a
horizontal drift of the whole robot costs only the root-position kernel (std 0.3 m x --std_scale 0.35 = 0.105 m): at
3 cm of drift it has lost 8 % of a term worth 0.5, i.e. < 1 % of the step reward. The real robot showed a slight
forward drift together with sliding feet on a wood floor.
  * PM_F1_W_ROOT_XY (kernel weight), PM_F1_ROOT_XY_STD (default 0.05 m):
        r += w * exp(-|p_xy - rp_xy|^2 / std^2)
    the world-frame horizontal distance between the robot root and the reference root of the tracked frame (episodes
    start on the reference, so this is the drift since the reset). At training time the imagined starts have a mean
    |xy err| of about 0.10 m (first scan, hook output), i.e. a 0.05 m kernel is saturated for most of them.
  * PM_F1_W_ROOT_VXY (negative; v2 of the fix, after that scan):
        r += w * |v_xy - v_ref_xy|^2
    the world-frame horizontal root velocity error: the drift rate, unsaturated, and the quantity a policy without a
    position / velocity observation can actually control.
  * PM_F1_W_FOOT_SLIP (negative), PM_F1_FOOT_SLIP_V0 (default 0 = unnormalized):
        r += w * mean_feet(c_sim * |v_foot_xy|^2 [/ v0^2])
    c_sim = sigmoid((0.045 - foot_z) / 0.005), the height-based contact indicator of the contact reward. With v0 the
    penalty is O(|w|) at a slip speed of v0, so w can be chosen against the tracking reward (about 4.6 per step);
    the first scan's unnormalized weights (-1 .. -4) gave 0.02-0.04 per step at the training slip RMS of 0.13 m/s.

2) IMU tilt / gyro-bias DR in MDP.obs (PM_F1_TILT_IN_OBS=1)
--------------------------------
A22's ``dr_v1`` configures a stateless IMU mounting tilt (+-2 deg) and gyro bias (+-0.02 rad/s) per episode and
implements them in ``ObsPipeline.raw_obs`` (tools/patch_partymimic.py). But the stateless observation path never calls
``raw_obs``: ``TrackingSim.observe`` (``not pipe.stateful``), the imagination (``_imag_step``) and the history rebuild of
the policy step (``policy_step``) all use ``MDP.obs(S, a_prev, xi, f)``, which ignored xi's imu_tilt / gyro_bias. The
tilt was sampled and shown to the critic / world model, but the policy never saw it (measured in the first scan run:
mean |obs(xi) - obs(0)| = 0.00000 in the gravity, angular-velocity and relative-orientation blocks while xi's tilt
averaged 0.0175 rad). With PM_F1_TILT_IN_OBS=1 this patch applies, inside ``MDP.obs``, exactly the A22 formula
``R_att = R @ so3_exp([tilt_roll, tilt_pitch, 0]), ang = R_att^T w + gyro_bias`` to the gravity vector, the
reference-relative orientation and the angular velocity, so the simulator collection, the imagination and the
history rebuild share one tilted observation.

usage: python tools/patch_partymimic_fix2.py /workspace/PartyMimic
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_partymimic import patch  # noqa: E402


def patch_reward_terms(repo: Path) -> None:
    """v1 terms of the fix: root-xy kernel and the (unnormalized) stance-foot slip penalty."""
    mdp = repo / "src" / "partymimic" / "mdp.py"
    patch(mdp,
          '''    w_wrist: float = 0.0
    wrist_std: float = 0.05
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""''',
          '''    w_wrist: float = 0.0
    wrist_std: float = 0.05
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""
    w_root_xy: float = 0.0
    root_xy_std: float = 0.05
    """F1 (PM_F1_W_ROOT_XY): kernel w_root_xy exp(-|p_xy - rp_xy|^2 / root_xy_std^2) on the world-frame horizontal root
    position error; the body tracking re-anchors the reference to the robot's root, so drift is otherwise almost free."""
    w_foot_slip: float = 0.0
    """F1 (PM_F1_W_FOOT_SLIP, negative): penalty w_foot_slip * mean_feet(c_sim * |v_foot_xy|^2) on a sliding stance foot."""''',
          marker="w_root_xy: float = 0.0")

    patch(mdp,
          '''        r_track = track(c)
        if c.w_wrist > 0:''',
          '''        r_track = track(c)
        if c.w_root_xy > 0:  # F1: horizontal root position (drift) kernel
            r_track = r_track + c.w_root_xy * torch.exp(-((rp[..., :2] - p[..., :2]) ** 2).sum(-1) / c.root_xy_std**2)
        if c.w_wrist > 0:''',
          marker="F1: horizontal root position (drift) kernel")

    patch(mdp,
          '''        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if w_contact > 0:''',
          '''        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if c.w_foot_slip != 0:  # F1: stance-foot sliding penalty (height-based contact indicator of the contact reward)
            fz = bp[..., self.feet, 2]
            if terrain.enabled:
                fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp[..., self.feet, 0], bp[..., self.feet, 1])
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            r = r + c.w_foot_slip * (c_sim * (bv[..., self.feet, :2] ** 2).sum(-1)).mean(-1) * CONTROL_DT
        if w_contact > 0:''',
          marker="F1: stance-foot sliding penalty")

    train = repo / "src" / "partymimic" / "train.py"
    patch(train,
          '''                    w_wrist=args.wrist_kernel, wrist_std=_rc.body_pos_std * _s * args.wrist_std_mult))''',
          '''                    w_wrist=args.wrist_kernel, wrist_std=_rc.body_pos_std * _s * args.wrist_std_mult,
                    w_root_xy=float(os.environ.get("PM_F1_W_ROOT_XY", "0")),
                    root_xy_std=float(os.environ.get("PM_F1_ROOT_XY_STD", "0.05")),
                    w_foot_slip=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0"))))''',
          marker='w_root_xy=float(os.environ.get("PM_F1_W_ROOT_XY", "0"))')


def patch_reward_terms_v2(repo: Path) -> None:
    """v2 terms of the fix (after the first weight scan): the root horizontal velocity error (drift rate) and a slip
    speed normalized by PM_F1_FOOT_SLIP_V0 so that the weight can be chosen against the tracking reward."""
    mdp = repo / "src" / "partymimic" / "mdp.py"
    patch(mdp,
          '''    w_foot_slip: float = 0.0
    """F1 (PM_F1_W_FOOT_SLIP, negative): penalty w_foot_slip * mean_feet(c_sim * |v_foot_xy|^2) on a sliding stance foot."""''',
          '''    w_foot_slip: float = 0.0
    """F1 (PM_F1_W_FOOT_SLIP, negative): penalty w_foot_slip * mean_feet(c_sim * |v_foot_xy|^2) on a sliding stance foot."""
    w_root_vxy: float = 0.0
    """F1 (PM_F1_W_ROOT_VXY, negative): penalty w_root_vxy * |v_xy - v_ref_xy|^2 on the world-frame horizontal root velocity
    error (the drift rate; unsaturated, unlike the position kernel)."""
    foot_slip_v0: float = 0.0
    """F1 (PM_F1_FOOT_SLIP_V0): if > 0, the slip penalty is w_foot_slip * c_sim * (|v_foot_xy| / v0)^2."""''',
          marker="w_root_vxy: float = 0.0")

    patch(mdp,
          '''            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            r = r + c.w_foot_slip * (c_sim * (bv[..., self.feet, :2] ** 2).sum(-1)).mean(-1) * CONTROL_DT''',
          '''            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            slip2 = (bv[..., self.feet, :2] ** 2).sum(-1)
            if c.foot_slip_v0 > 0:  # F1 v2: slip speed normalized by v0 (m/s): the penalty is O(|w|) at |v| = v0
                slip2 = slip2 / c.foot_slip_v0 ** 2
            r = r + c.w_foot_slip * (c_sim * slip2).mean(-1) * CONTROL_DT
        if c.w_root_vxy != 0:  # F1 v2: horizontal root velocity error (the drift rate)
            r = r + c.w_root_vxy * ((v[..., :2] - m.root_v[f][..., :2]) ** 2).sum(-1) * CONTROL_DT''',
          marker="F1 v2: horizontal root velocity error")

    train = repo / "src" / "partymimic" / "train.py"
    patch(train,
          '''                    root_xy_std=float(os.environ.get("PM_F1_ROOT_XY_STD", "0.05")),''',
          '''                    root_xy_std=float(os.environ.get("PM_F1_ROOT_XY_STD", "0.05")),
                    w_root_vxy=float(os.environ.get("PM_F1_W_ROOT_VXY", "0")),
                    foot_slip_v0=float(os.environ.get("PM_F1_FOOT_SLIP_V0", "0")),''',
          marker='w_root_vxy=float(os.environ.get("PM_F1_W_ROOT_VXY", "0"))')


def patch_tilt_in_obs(repo: Path) -> None:
    """Stateless IMU tilt / gyro bias of xi inside MDP.obs (the observation path the stateless collection, the
    imagination and the history rebuild share); active only with PM_F1_TILT_IN_OBS=1."""
    mdp = repo / "src" / "partymimic" / "mdp.py"
    patch(mdp,
          "from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_log, yaw_mat",
          "import os\n\nfrom .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_exp, so3_log, yaw_mat",
          marker="so3_exp, so3_log, yaw_mat")

    patch(mdp,
          '''from .sensing import SensingCfg, obs_noise
''',
          '''from .sensing import SensingCfg, obs_noise

_F1_TILT_IN_OBS = os.environ.get("PM_F1_TILT_IN_OBS", "0") == "1"  # F1 fix #2: stateless IMU tilt / gyro bias inside MDP.obs
''',
          marker='_F1_TILT_IN_OBS = os.environ.get("PM_F1_TILT_IN_OBS", "0") == "1"')

    patch(mdp,
          '''    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg()):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg''',
          '''    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg(), xi_layout=None):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.xi_layout, self.sensing = xi_layout, sensing  # F1: xi slices of the stateless IMU tilt / gyro bias''',
          marker="self.xi_layout, self.sensing = xi_layout, sensing")

    patch(mdp,
          '''        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        o = (q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel)''',
          '''        g_b = -R[..., 2, :]  # R^T (0,0,-1)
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
        o = (q - self.default_q - dq0, qd, w_b, g_b, a_prev, rel)''',
          marker="w_b = mv3(Rt, w)")

    train = repo / "src" / "partymimic" / "train.py"
    s = train.read_text()
    wrong = 'w_foot_slip=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0")), xi_layout=layout))'
    if wrong in s:  # repair the first version of this patch, where xi_layout had landed inside RewardCfg(...)
        train.write_text(s.replace(wrong, 'w_foot_slip=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0"))), xi_layout=layout)'))
    patch(train,
          '''                    w_foot_slip=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0"))))''',
          '''                    w_foot_slip=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0"))), xi_layout=layout)''',
          marker='w_foot_slip=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0"))), xi_layout=layout)')


if __name__ == "__main__":
    repo = Path(sys.argv[1]).resolve()
    patch_reward_terms(repo)
    patch_reward_terms_v2(repo)
    patch_tilt_in_obs(repo)
