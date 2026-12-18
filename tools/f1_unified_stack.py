"""External-goal contracts for the work/d2 joint tracker (no training runtime needed)."""
from __future__ import annotations

import ast
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
D2 = REPO / "work/d2"
PM = D2 / "pm"
XML = PM / "assets/f1/f1_party.xml"
XML_SHA = "23f7b527febc1dace8c11472d7908546330b6ebd4774353a25e67ce8329df4b8"
H, O, K, J, G = 10, 99, 10, 29, 730  # H is the original and legacy default.
DT, SUBSTEPS = 0.02, 4
ABI = "f1_d2_external_goal_v1"
HISTORY_ABIS = {H: ABI, 20: "f1_d2_external_goal_h20_v1"}
PHASE_ARG = "reference_contact_phase"
GROUND_PHASE = "sole_ground_z_height_only_v1"
GROUND_ABI = "f1_d2_external_goal_ground_z_height_only_v1"
GROUND_FLAG = "--ground-height-phase"

# Qualified imports keep the root tools and work/d2 implementations distinct.
sys.path.insert(0, str(REPO))
from work.d2.tools import f1_ref_stream as ref


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tables():
    source = PM / "src/partymimic/f1/f1_constants.py"
    keys = {"F1_JOINT_NAMES", "DEFAULT_JOINT_POS", "TRACKED_BODIES", "LEG", "UPPER"}
    out = {node.targets[0].id: ast.literal_eval(node.value)
           for node in ast.parse(source.read_text()).body
           if isinstance(node, ast.Assign) and len(node.targets) == 1
           and isinstance(node.targets[0], ast.Name) and node.targets[0].id in keys}
    names = tuple(out["F1_JOINT_NAMES"])
    gains = out["LEG"] | out["UPPER"]
    pd = np.array([gains[n.removeprefix("left_").removeprefix("right_").removesuffix("_joint")]
                   for n in names]).T
    q0 = np.zeros(J)
    for pattern, value in out["DEFAULT_JOINT_POS"].items():
        q0[[bool(re.fullmatch(pattern, n)) for n in names]] = value
    kp, _, effort, _ = pd
    scale = 0.25 * effort / kp
    scale[["ankle" in n for n in names]] *= 0.5  # work/d2/run.sh
    return names, tuple(out["TRACKED_BODIES"]), pd, q0, scale


def history_length(value):
    if not isinstance(value, (int, np.integer)) or value not in HISTORY_ABIS:
        raise ValueError(f"unsupported observation history {value!r}; expected H=10 or H=20")
    return int(value)


def metadata(history=H, *, ground_height_phase=False):
    history = history_length(history)
    if ground_height_phase and history != H:
        raise ValueError("ground-height phase requires H=10")
    names, tracked, (kp, kd, _, _), q0, scale = tables()
    fmt = lambda a: ",".join(str(float(x)) for x in a)
    meta = dict(abi=HISTORY_ABIS[history], reference_interface="external_goal", model_xml_sha256=XML_SHA,
                observation_history=str(history), observation_dim=str(O), goal_frames=str(K),
                control_dt=str(DT), joint_names=",".join(names), body_names=",".join(tracked),
                joint_stiffness=fmt(kp), joint_damping=fmt(kd), default_joint_pos=fmt(q0),
                action_scale=fmt(scale), observation_names="joint_pos,joint_vel,base_ang_vel,"
                "projected_gravity,actions,motion_anchor_ori_b", tilt_in_obs="1")
    if ground_height_phase:
        meta.update(abi=GROUND_ABI, **{PHASE_ARG: GROUND_PHASE})
    return meta


def finite(label, *arrays):
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError(f"nonfinite {label}")


def reference_samples(path, *, native_only=False):
    """Read validated source samples, without resampling (shared with experimental PPO)."""
    names, tracked, *_ = tables()
    with np.load(path, allow_pickle=False) as x:
        fps = float(np.asarray(x["fps"]).item())
        q = np.asarray(x["joint_pos"], dtype=np.float32)
        p, quat = (np.asarray(x[key], dtype=np.float32) for key in ("body_pos_w", "body_quat_w"))
        if "joint_names" in x and tuple(x["joint_names"].astype(str)) != names:
            raise ValueError("reference joint_names must match D2 joint order")
        if "body_names" in x and (not x["body_names"].size or str(x["body_names"].astype(str)[0]) != tracked[0]):
            raise ValueError(f"reference body 0 must be {tracked[0]}")
    if (not np.isfinite(fps) or fps <= 0 or q.ndim != 2 or q.shape[1] != J or not len(q)
            or p.ndim != 3 or quat.ndim != 3 or p.shape[0] != len(q) or quat.shape[0] != len(q)
            or not p.shape[1] or p.shape[1] != quat.shape[1] or p.shape[-1] != 3 or quat.shape[-1] != 4):
        raise ValueError("expected fps > 0, joint_pos (N,29), body_pos_w (N,B,3), body_quat_w (N,B,4)")
    if native_only and fps != 50:
        raise ValueError(f"ground-height phase requires native 50 Hz references: {path} has {fps} Hz")
    p, quat = p[:, 0], quat[:, 0]
    finite("reference", p, quat, q)
    norm = np.linalg.norm(quat.astype(float), axis=1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("zero reference quaternion")
    quat = (quat / norm).astype(np.float32)
    return p, quat, q, fps


def load_reference(path, *, native_only=False):
    """Read a PartyMimic motion. Preserve every sample on a native 50 Hz grid."""
    p, quat, q, fps = reference_samples(path, native_only=native_only)
    source_frames = len(q)
    if fps != 50 and source_frames > 1:
        # Integer rounding tolerance avoids a floating-point loss on aligned endpoints.
        n = int(np.floor((source_frames - 1) * 50 / fps + 1e-9)) + 1
        t = np.minimum(np.arange(n) * (fps / 50), source_frames - 1)
        i = np.minimum(t.astype(int), source_frames - 2)
        a = (t - i).astype(np.float32)
        p = p[i] + a[:, None] * (p[i + 1] - p[i])
        q = q[i] + a[:, None] * (q[i + 1] - q[i])
        quat = ref.quat_slerp(quat[i], quat[i + 1], a)
    R = ref.quat_to_mat(quat)
    v = ref.gradient(p, DT)
    w = np.zeros_like(v)
    if len(q) > 1:
        for f in range(len(q)):
            lo, hi = max(f - 1, 0), min(f + 1, len(q) - 1)
            w[f] = ref.so3_log(R[hi] @ R[lo].T) / ((hi - lo) * DT)
    # MotionLib rotates world velocities by R^T. The old NumPy RefStream
    # preprocess transposes R twice in its einsum, yielding R @ velocity.
    Rt = R.transpose(0, 2, 1)
    local = lambda x: (Rt @ x[..., None])[..., 0].astype(np.float32)
    arrays = dict(root_p=p.astype(np.float32), root_quat=quat.astype(np.float32), root_R=R, q=q,
                  root_v=v, root_w=w, qd=ref.gradient(q, DT), root_v_local=local(v), root_w_local=local(w))
    finite("reference velocities", *arrays.values())
    return arrays, dict(source_fps=fps, source_frames=source_frames, frames_total=len(q),
                        end_s=(len(q) - 1) * DT)


def goal_at(d, f):
    return ref.goal_from_arrays(*(d[k] for k in ("root_p", "root_R", "root_v_local", "root_w_local", "q", "qd")),
                                f, K, len(d["q"]) - 1)


def tilt_matrix(roll, pitch):
    """D2 so3_exp([roll, pitch, 0]); angles in radians, not Euler composition."""
    a = np.hypot(roll, pitch)
    if not a:
        return np.eye(3)
    r, p = roll / a, pitch / a
    cross = np.array([[0, 0, p], [0, 0, -r], [-p, r, 0]])
    return np.eye(3) + np.sin(a) * cross + (1 - np.cos(a)) * (cross @ cross)


def observation(q, qd, omega_body, R, R_ref, previous, q0, mounting, bias):
    """D2 MDP.obs, with zero encoder offset/noise and explicit stateless tilt/gyro bias."""
    R_att = R @ mounting
    return np.concatenate((q - q0, qd, mounting.T @ omega_body + bias, -R_att[2],
                           previous, ref.mat_to_6d(R_att.T @ R_ref))).astype(np.float32)
