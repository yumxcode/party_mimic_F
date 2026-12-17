"""F1 29DOF (NIO F1, SYS-SPEC-0002-V1.1) entity for PartyMimic.

Kinematics, inertias and joint limits come from the vendor MJCF
``F1_29DOF/mjcf/robot/f1/f1_serial.xml`` (md5 a6c135b5…, byte-identical to the asset used by the
Beyondminic-Weilai-X1 F1 dance line, whose nine retargeting gates this project reuses).

Actuators: joint-side PD with the gains of ``F1_29DOF/F1 下肢 kp_kd 选取.html`` for the legs and
the X1 PlanB gains for the upper body (``Beyondminic-Weilai-X1/F1_29DOF/f1_kp_kd.json``):

    hip_pitch 70/9.5   hip_roll 70/9.0   hip_yaw 90/4.2   knee 90/6.9
    ankle_pitch 60/4.6 ankle_roll 45/2.4
    lumbar_yaw 90/8    lumbar_roll 70/8  lumbar_pitch 100/8
    shoulder_pitch/roll 40/4   shoulder_yaw 40/2   elbow_pitch 30/1.9
    elbow_yaw 20/1.0   wrist_pitch/roll 15/1.0

The leg damping ratios were designed for these gains on the reflected motor armature
(EC-A8116-P1-18: 197 kg·mm² × 18² = 0.0638 kg·m²; EC-A4315-P2-36 ×2 through the parallel-ankle
linkage: pitch 0.196, roll 0.068 kg·m²), giving zeta 0.5–0.9. The upper-body armature is not
documented for F1; 0.01 kg·m² is used (the legs are the only ones the gains were derived for).
"""

from __future__ import annotations

import os
from dataclasses import replace

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.dr import DomainRandCfg
from partymimic.robot import MotionArrays, RobotSpec
from partymimic.sensing import SensingCfg

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MJCF_PATH = os.path.join(REPO, "assets", "f1", "f1_party.xml")
MOTION_DIR = os.path.join(REPO, "data", "motions", "f1")

# Joint order of the MJCF (legs -> lumbar -> arms). PartyMimic asserts that the compiled entity's
# joint order equals this tuple, and the motion files are stored in it.
F1_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "lumbar_yaw_joint", "lumbar_roll_joint", "lumbar_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "left_wrist_pitch_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_pitch_joint", "right_elbow_yaw_joint",
    "right_wrist_pitch_joint", "right_wrist_roll_joint",
]  # fmt: skip

# Bodies in the tracking reward; the first one is the root (anchor). Same set as BeyondMimic's G1,
# with F1's link names (leg links have no _link suffix).
TRACKED_BODIES = [
    "base_link", "left_hip_roll", "left_knee_pitch", "left_ankle_roll",
    "right_hip_roll", "right_knee_pitch", "right_ankle_roll", "lumbar_pitch_link",
    "left_shoulder_roll_link", "left_elbow_pitch_link", "left_wrist_roll_link",
    "right_shoulder_roll_link", "right_elbow_pitch_link", "right_wrist_roll_link",
]  # fmt: skip

# joint -> (kp, kd, effort limit, armature)
LEG = {
    "hip_pitch": (70.0, 9.5, 130.0, 0.0638),
    "hip_roll": (70.0, 9.0, 130.0, 0.0638),
    "hip_yaw": (90.0, 4.2, 130.0, 0.0638),
    "knee_pitch": (90.0, 6.9, 130.0, 0.0638),
    "ankle_pitch": (60.0, 4.6, 241.875, 0.196),
    "ankle_roll": (45.0, 2.4, 218.4, 0.068),
}
UPPER = {
    "lumbar_yaw": (90.0, 8.0, 150.0, 0.01),
    "lumbar_roll": (70.0, 8.0, 150.0, 0.01),
    "lumbar_pitch": (100.0, 8.0, 180.0, 0.01),
    "shoulder_pitch": (40.0, 4.0, 20.0, 0.01),
    "shoulder_roll": (40.0, 4.0, 20.0, 0.01),
    "shoulder_yaw": (40.0, 2.0, 20.0, 0.01),
    "elbow_pitch": (30.0, 1.9, 20.0, 0.01),
    "elbow_yaw": (20.0, 1.0, 20.0, 0.01),
    "wrist_pitch": (15.0, 1.0, 10.0, 0.01),
    "wrist_roll": (15.0, 1.0, 10.0, 0.01),
}


def gains(joint_name: str) -> tuple[float, float, float, float]:
    key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return LEG[key] if key in LEG else UPPER[key]


def action_scale(joint_name: str) -> float:
    """BeyondMimic's 0.25 * effort / stiffness (rad per unit action).

    The ankle effort limits (241.9 / 218.4 N·m, parallel linkage) make the formula give ~1.0 / 1.2 rad per
    unit action, i.e. one unit of action moves the ankle target by a full radian. ``PM_F1_ANKLE_SCALE_MULT``
    scales the two ankle joints only (1.0 = the deployed baseline; 0.5 / 0.25 = the reduced candidates).
    """
    kp, _, effort, _ = gains(joint_name)
    s = 0.25 * effort / kp
    if joint_name.startswith(("left_ankle", "right_ankle")):
        s *= ANKLE_SCALE_MULT
    return s


DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.2915,
    ".*_knee_pitch_joint": 0.45,
    ".*_ankle_pitch_joint": -0.1585,
}

# ------------------------------------------------------------------ sim2real domain randomization
# The deployed F1 dance policy (f1_dance_v6b_s0) was trained with PartyMimic's default DR (friction
# 0.3-1.2, joint offset 0.01 rad, CoM offset of the com_body). The real-robot replay showed three gaps:
#   (1) flight phase: ankle tracking error 0.16-0.18 rad and 10-12 N·m vs MuJoCo 0.06 rad / 2 N·m;
#   (2) double support: a 4 Hz pitch micro-oscillation (wy_std 0.41 vs 0.25);
#   (3) f=150..225: a ~3 deg backward lean (CoM_x +2.6..3.2 cm).
# ``dr_v1`` adds the terms that target those gaps, with ranges from the F1 actuator / contact data:
#   * contact: foot-sphere solref time constant 0.004-0.02 s, damping ratio 0.8-2.0 (foot pad + floor
#     compliance; MuJoCo averages the two geoms' solref, so the foot side alone moves the contact);
#   * actuator: kp x0.8-1.2, kd x0.7-1.3 (motor torque constant / current loop), armature x0.8-1.2 and
#     passive damping x0.5-2.0 (the ankle lag and flight-phase torque gap), **force range x0.7-1.0**
#     (torque limit); action command lag 1-4 physics substeps (5-20 ms) is PartyMimic's default
#     (--act_lag 1,4) and is retained — it is the whole 20 ms control period, so it cannot be widened
#     without changing the physics substep. The training stack's stateful observation-delay chain is
#     disabled by train.py's CUDA-graph assert; observation delay is therefore represented by the
#     action-command lag + observation noise, and is listed as unresolved in the report.
#   * mass: com_body mass x0.9-1.1, per-link mass x0.9-1.1 (pseudo-inertia), CoM x +-4 cm and y/z +-5 cm
#     in the com_body (lumbar_pitch_link) frame. That link is 6.057 kg of 32.22 kg = 18.8 %, so the
#     whole-body CoM range is only +-0.75 cm; it does NOT cover the user's +2.6..3.2 cm whole-body shift
#     (which would need a -14..-17 cm local offset or a payload/backpack term);
#   * observation: joint pos 0.02 rad, joint vel 0.8 rad/s, ang vel 0.3 rad/s, gravity 0.08, ref ori 0.08
#     (Table A.1 noise widened to the F1 encoder/IMU chain), stateless IMU mounting tilt +-2 deg and gyro
#     bias +-0.02 rad/s per episode (patch_partymimic.py; the training stack's stateful IMU filter chain is
#     disabled by train.py's CUDA-graph assert, so the tilt/bias are applied statelessly);
#   * joint encoder offset: ankle 0.03 rad, other joints 0.01 rad.
# External pushes are not randomized: PartyMimic's collection CUDA graph asserts that no pushes are
# enabled (train.py), and the reported gaps are tracking/oscillation gaps rather than fall robustness.
ANKLE_SCALE_MULT = float(os.environ.get("PM_F1_ANKLE_SCALE_MULT", "1.0"))
DR_PROFILE = os.environ.get("PM_F1_DR_PROFILE", "baseline")


def _dr(profile: str) -> tuple[DomainRandCfg, SensingCfg, tuple[tuple[float, float], ...]]:
    """(DomainRandCfg, SensingCfg, com_range) of a named profile. ``baseline`` = the deployed policy's
    configuration (PartyMimic defaults); ``dr_v1`` = the sim2real-gap DR above; ``dr_v2`` = dr_v1 with a
    whole-body-equivalent torso-payload CoM range (com_range x +-0.17 m on lumbar_pitch_link, 18.8 % of
    mass => whole-body CoM +-3.2 cm, covering the user's +2.6..3.2 cm); ``dr_v3`` = dr_v1 + a torso
    payload mass x fore-aft position term (<=6 kg, +-0.21 m on lumbar_pitch_link => whole-body CoM
    ~+-3.3 cm); ``dr_v3_mid`` = the same with <=2.6 kg (~+-1.6 cm) as a dose control; ``dr_v1_delay`` =
    dr_v1 with a 0/1-policy-step observation delay held with probability 0.5 (stateful; train with
    PM_F1_EAGER_COLLECT=1); ``dr_v1_lite`` = dr_v1 with only the eccentric ("com") terms reduced
    (sim2real fix #2, 2026-12-11, the user's call: the real robot drifted forward and "shuffled along"):
    com_body mass and per-link mass x0.95-1.05 (dr_v1: x0.9-1.1), com_body CoM x in [-2.5, +1.0] cm
    (dr_v1: +-4 cm; +x = forward), y / z +-3 cm (dr_v1: +-5 cm). Whole-body CoM spread of these terms
    (tools/f1_dr_com_stats.py): x std 0.44 -> 0.19 cm, forward maximum 0.84 -> 0.22 cm, norm mean
    0.97 -> 0.54 cm. Every other dr_v1 term (contact solref, PD gains, armature, damping, torque limit,
    joint offsets, observation noise, IMU tilt / gyro bias, action lag) is unchanged."""
    if profile == "baseline":
        return (DomainRandCfg(), SensingCfg(),
                ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)))
    if profile in ("dr_v1", "dr_v2", "dr_v1_lite"):
        mass = (0.95, 1.05) if profile == "dr_v1_lite" else (0.9, 1.1)
        dr = DomainRandCfg(
            friction_range=(0.3, 1.2),
            joint_offset={".*": 0.01, ".*ankle.*": 0.03},
            com_mass_range=mass,
            link_mass_range=mass,
            solref_geoms=r".*ankle_roll_sphere.*",
            solref_timeconst=(0.004, 0.02),
            solref_dampratio=(0.8, 2.0),
            pd_gain_scale=((tuple(range(len(F1_JOINT_NAMES))), (0.8, 1.2), (0.7, 1.3)),),
            armature_range=(0.8, 1.2),
            damping_range=(0.5, 2.0),
            effort_scale_range=(0.7, 1.0),
        )
        sensing = SensingCfg(noise_joint_pos=0.02, noise_joint_vel=0.8, noise_ang_vel=0.3,
                             noise_gravity=0.08, noise_ref_ori=0.08, imu_tilt=0.035, gyro_bias=0.02)
        if profile == "dr_v1_lite":
            return dr, sensing, ((-0.025, 0.010), (-0.03, 0.03), (-0.03, 0.03))
        com_x = 0.04 if profile == "dr_v1" else 0.17
        return dr, sensing, ((-com_x, com_x), (-0.05, 0.05), (-0.05, 0.05))
    if profile in ("dr_v3", "dr_v3_mid"):
        base, sensing, com_range = _dr("dr_v1")
        payload = 6.0 if profile == "dr_v3" else 2.6
        return (replace(base, torso_payload=payload, torso_payload_p0=0.25,
                        torso_payload_body="lumbar_pitch_link", torso_payload_pos=(-0.21, 0.21)),
                sensing, com_range)
    if profile == "dr_v1_t1":
        # fix #2 dose control of the T arm: dr_v1 with the stateless IMU tilt DR at +-1 deg (dr_v1: +-2 deg); the tilt
        # reaches the policy observation only with PM_F1_TILT_IN_OBS=1 (tools/patch_partymimic_fix2.py)
        base, sensing, com_range = _dr("dr_v1")
        return base, replace(sensing, imu_tilt=0.01745), com_range
    if profile in ("dr_v1_lite_tilt", "dr_v1_lite_t1"):
        # fix #2 combination candidates: dr_v1_lite (reduced eccentric DR) + the stateless IMU tilt DR in the policy
        # observation (PM_F1_TILT_IN_OBS=1); *_t1 uses +-1 deg (dr_v1: +-2 deg)
        base, sensing, com_range = _dr("dr_v1_lite")
        if profile.endswith("_t1"):
            sensing = replace(sensing, imu_tilt=0.01745)
        return base, sensing, com_range
    if profile == "dr_v1_delay":
        base, sensing, com_range = _dr("dr_v1")
        return base, replace(sensing, delay_hold_prob=0.5), com_range
    raise ValueError(f"unknown PM_F1_DR_PROFILE {profile!r}")


_DR, _SENSING, _COM_RANGE = _dr(DR_PROFILE)

# Effective DR ranges, printed at import so the training log / CHECKPOINT.md record what was applied.
DR_SUMMARY = {"profile": DR_PROFILE, "com_range": _COM_RANGE, "ankle_scale_mult": ANKLE_SCALE_MULT}
if DR_PROFILE in ("dr_v3", "dr_v3_mid"):
    _payload = 6.0 if DR_PROFILE == "dr_v3" else 2.6
    _shift_cm = _payload * 0.21 / (32.2196 + _payload) * 100.0
    DR_SUMMARY.update({"torso_payload_kg": _payload, "torso_payload_pos_m": (-0.21, 0.21),
                       "whole_body_com_x_cm": round(_shift_cm, 2)})
if DR_PROFILE == "dr_v1_delay":
    DR_SUMMARY.update({"delay_hold_prob": 0.5, "obs_delay_steps": "0/1"})
if DR_PROFILE == "dr_v1_lite":
    DR_SUMMARY.update({"mass_scale": (0.95, 1.05), "eccentric_dr": "reduced; com_range x: +x = forward"})
if DR_PROFILE.endswith("_t1"):
    DR_SUMMARY.update({"imu_tilt_deg": 1.0, "note": "the tilt DR must reach the observation (PM_F1_TILT_IN_OBS=1)"})
# sim2real fix #2 (2026-12-11): reward terms of tools/patch_partymimic_fix2.py (training reward only; 0 = off)
DR_SUMMARY.update(root_xy_weight=float(os.environ.get("PM_F1_W_ROOT_XY", "0")),
                  root_xy_std=float(os.environ.get("PM_F1_ROOT_XY_STD", "0.05")),
                  foot_slip_weight=float(os.environ.get("PM_F1_W_FOOT_SLIP", "0")))
# v2 of the fix: the root horizontal velocity error and the slip-speed normalization (same patch file)
DR_SUMMARY["tilt_in_obs"] = os.environ.get("PM_F1_TILT_IN_OBS", "0") == "1"  # fix #2: IMU tilt / gyro bias reach MDP.obs
DR_SUMMARY["ankle_diamond_lim"] = os.environ.get("PM_F1_ANKLE_DIAMOND_LIM", "1") == "1"  # F1 parallel-ankle FK diamond limit
DR_SUMMARY.update(root_vxy_weight=float(os.environ.get("PM_F1_W_ROOT_VXY", "0")),
                  foot_slip_v0=float(os.environ.get("PM_F1_FOOT_SLIP_V0", "0")))
print(f"[f1] DR_SUMMARY={DR_SUMMARY}", flush=True)


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    # Self-collision off (as PartyMimic does for G1): colliding geoms only touch the ground.
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 0, 1
    return spec


def _actuators() -> tuple[BuiltinPositionActuatorCfg, ...]:
    acts = []
    for name in F1_JOINT_NAMES:
        kp, kd, effort, armature = gains(name)
        acts.append(BuiltinPositionActuatorCfg(
            target_names_expr=(name,), stiffness=kp, damping=kd,
            effort_limit=effort, armature=armature,
        ))
    return tuple(acts)


def get_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.586), joint_pos=DEFAULT_JOINT_POS,
                                             joint_vel={".*": 0.0}),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=_actuators(), soft_joint_pos_limit_factor=0.9),
    )


def load_motion_npz(path: str) -> MotionArrays:
    """PartyMimic npz: body 0 = pelvis, joint_pos in F1_JOINT_NAMES order, fps."""
    d = np.load(path)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    return d["body_pos_w"][:, 0], d["body_quat_w"][:, 0], d["joint_pos"], fps


SPEC = RobotSpec(
    name="f1",
    mjcf_path=MJCF_PATH,
    joint_names=tuple(F1_JOINT_NAMES),
    tracked_bodies=tuple(TRACKED_BODIES),
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale={n: action_scale(n) for n in F1_JOINT_NAMES},
    com_body="lumbar_pitch_link",
    com_range=_COM_RANGE,
    robot_cfg=get_robot_cfg,
    motion_dir=MOTION_DIR,
    motion_glob="*.npz",
    load_motion=load_motion_npz,
    feet_bodies=("left_ankle_roll", "right_ankle_roll"),
    dr=_DR,
    sensing=_SENSING,
)
