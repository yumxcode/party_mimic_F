#!/usr/bin/env python3
"""Waist (lumbar) interface wrench time history of the F1 in plain MuJoCo, for structural load cases.

Physics, observation layout and the policy loop are those of tools/f1_sim2sim.py (the training physics rebuilt on
CPU: f1_party.xml + mjlab ground + position actuators, dt 0.005 s = 200 Hz, 4 substeps per 20 ms control step).

Modes
  policy     closed-loop rollout of a baked ONNX policy (tools/export_onnx.py) on its reference clip; one CSV row
             per physics step (200 Hz), nothing filtered.
  ref_id     inverse-dynamics replay of a reference motion npz at its own rate (50 Hz): qpos/qvel from the
             reference (central differences), qacc from the velocities, mj_inverse + mj_rnePostConstraint. This is
             the load of the *design* motion (ballistic flight arcs included), not of a controller; the 50 Hz
             sampling limits how sharp a landing transient can be.
  ref_id with --upper_mass_kg: same replay with every body of the upper-body subtree scaled so that the subtree
             mass equals the given value (masses and inertias x the same factor, COM positions unchanged).

Wrench definition (written into every manifest.json)
  * Quantity: MuJoCo ``cfrc_int[lumbar_yaw_link]`` = the wrench that the parent (base_link = pelvis / lower
    waist bracket) exerts on the whole upper-body subtree (lumbar_yaw_link + lumbar_roll_link + lumbar_pitch_link
    + both arms, 17 bodies) through the lumbar chain: gravity + inertia + constraint reactions + actuator
    torques. Verified: world-aligned axes, origin at the subtree COM, +z supporting the upper body at rest.
  * Sign: the CSV ``waist_f*`` / ``waist_m*`` columns are the OPPOSITE, i.e. the force the UPPER body exerts on
    the lower waist (upper-on-lower): at rest waist_fz = -m_upper * g. The raw parent-on-child wrench is kept in
    the ``cfrc_raw_*`` columns.
  * Reference point: the intersection of the lumbar roll and pitch joint axes (the MJCF cross-shaft centre),
    base_link + (0.00245, 0, 0.2420) m; moments are translated there (M_A = M_P + (P - A) x F).
  * Frame: columns without suffix are in the base_link (pelvis / lower waist) frame: +X forward, +Y left, +Z up
    (MJCF: left hip at +Y, gravity -Z). ``*_world`` columns: world-aligned axes of the recorded MuJoCo state.

Usage:
  python tools/f1_waist_wrench.py --mode policy --onnx <baked.onnx> --out_dir <dir> --condition <name>
  python tools/f1_waist_wrench.py --mode ref_id --ref_npz <motion.npz> --out_dir <dir> --condition <name> [--upper_mass_kg 21.316]
  python tools/f1_waist_wrench.py --selfcheck
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1_sim2sim as s2s  # noqa: E402

REPO = s2s.REPO
DECIMATION = s2s.DECIMATION
LUMBAR_JOINTS = ("lumbar_yaw_joint", "lumbar_roll_joint", "lumbar_pitch_joint")
LUMBAR_AXES_BASE = {"yaw": "+Z (vertical, base_link)", "roll": "+X (forward axis, base_link)", "pitch": "+Y (left axis, base_link)"}
UPPER_BODY = "lumbar_yaw_link"
COLUMNS = [
    "sim_time_s", "control_frame", "substep",
    "waist_fx", "waist_fy", "waist_fz", "waist_mx", "waist_my", "waist_mz",
    "waist_fx_world", "waist_fy_world", "waist_fz_world", "waist_mx_world", "waist_my_world", "waist_mz_world",
    "cfrc_raw_tx_world", "cfrc_raw_ty_world", "cfrc_raw_tz_world", "cfrc_raw_fx_world", "cfrc_raw_fy_world", "cfrc_raw_fz_world",
    "waist_yaw_rad", "waist_roll_rad", "waist_pitch_rad",
    "waist_yaw_vel", "waist_roll_vel", "waist_pitch_vel",
    "waist_yaw_tau_act", "waist_roll_tau_act", "waist_pitch_tau_act",
    "waist_yaw_tau_con", "waist_roll_tau_con", "waist_pitch_tau_con",
    "waist_yaw_tau_pass", "waist_roll_tau_pass", "waist_pitch_tau_pass",
    "upper_com_x_world", "upper_com_y_world", "upper_com_z_world",
    "upper_com_vx_world", "upper_com_vy_world", "upper_com_vz_world",
    "upper_com_ax_world", "upper_com_ay_world", "upper_com_az_world",
    "upper_ang_ax_world", "upper_ang_ay_world", "upper_ang_az_world",
    "base_x_world", "base_y_world", "base_z_world", "base_qw", "base_qx", "base_qy", "base_qz",
    "base_r00", "base_r01", "base_r02", "base_r10", "base_r11", "base_r12", "base_r20", "base_r21", "base_r22",
    "ref_point_x_world", "ref_point_y_world", "ref_point_z_world",
    "foot_contacts", "foot_normal_force_n",
]


def build_model(upper_mass_kg: float | None):
    tables = s2s.f1_tables()
    names = list(tables["F1_JOINT_NAMES"])
    g = [s2s.gains(tables, n) for n in names]
    kp, kd, effort, armature = [x[0] for x in g], [x[1] for x in g], [x[2] for x in g], [x[3] for x in g]
    mjcf = REPO / "assets/f1/f1_party.xml"
    scale = None
    if upper_mass_kg is not None:
        m0 = s2s.build_model(mjcf, names, kp, kd, effort, armature)
        scale = float(upper_mass_kg / m0.body_subtreemass[m0.body(UPPER_BODY).id])
        # rewrite the inertial elements of the upper-body subtree in a temporary copy of the MJCF
        tree = ET.parse(mjcf)
        root = tree.getroot()
        upper = []
        for b in root.iter("body"):
            n = b.get("name", "")
            if n in ("lumbar_yaw_link",) or n.startswith(("lumbar_", "left_shoulder", "left_elbow", "left_wrist",
                                                            "right_shoulder", "right_elbow", "right_wrist")):
                upper.append(b)
        for b in upper:
            for inertial in b.findall("inertial"):
                inertial.set("mass", f"{float(inertial.get('mass')) * scale:.9g}")
                inertial.set("diaginertia", " ".join(f"{float(x) * scale:.9g}" for x in inertial.get("diaginertia").split()))
        tmp = tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, dir=str(mjcf.parent))
        tree.write(tmp.name)
        tmp.close()
        model = s2s.build_model(Path(tmp.name), names, kp, kd, effort, armature)
        Path(tmp.name).unlink()
    else:
        model = s2s.build_model(mjcf, names, kp, kd, effort, armature)
    s2s.apply_mujoco_cfg(model)
    return model, names, kp, kd, effort, armature, scale


def waist_geometry(model):
    """Cross-shaft centre (roll/pitch axis intersection) in the base_link frame, and the ids used everywhere."""
    W = model.body(UPPER_BODY).id
    roll = model.body("lumbar_roll_link").id
    pitch = model.body("lumbar_pitch_link").id
    A_base = model.body_pos[W] + model.body_pos[roll] + model.body_pos[pitch]
    assert np.allclose(model.body_pos[pitch], 0), "pitch joint offset from the roll joint is not zero"
    dof = np.array([model.jnt_dofadr[model.joint(j).id] for j in LUMBAR_JOINTS])
    qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in LUMBAR_JOINTS])
    feet = [model.body(b).id for b in ("left_ankle_roll", "right_ankle_roll")]
    foot_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] in feet}
    sub = []
    for j in range(1, model.nbody):
        k = j
        while k > 0 and k != W:
            k = int(model.body_parentid[k])
        if k == W:
            sub.append(j)
    return dict(W=W, B=model.body("base_link").id, A_base=A_base, dof=dof, qadr=qadr, foot_geoms=foot_geoms,
                m_upper=float(model.body_subtreemass[W]), sub=np.array(sub), sub_mass=model.body_mass[np.array(sub)])


def subtree_com_motion(model, data, geo):
    """Mass-averaged mj_objectVelocity / mj_objectAcceleration (world frame) over the upper-body bodies.
    MuJoCo's object accelerations include gravity (a* = a + g), so the parent force satisfies F_c = m a* exactly;
    the true COM acceleration is a* - g. (data.cacc / cvel of the root body are NOT the subtree COM motion.)"""
    vel = np.zeros(6)
    acc = np.zeros(6)
    buf = np.zeros(6)
    for j, mj in zip(geo["sub"], geo["sub_mass"]):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, int(j), buf, 0)
        vel += mj * buf
        mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_BODY, int(j), buf, 0)
        acc += mj * buf
    return vel / geo["m_upper"], acc / geo["m_upper"]   # [ang(3), lin(3)], world axes, lin acc includes +g


def foot_contacts(model, data, foot_geoms):
    n, fsum = 0, 0.0
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 in foot_geoms or c.geom2 in foot_geoms:
            mujoco.mj_contactForce(model, data, i, f6)
            n += 1
            fsum += max(f6[0], 0.0)
    return n, fsum


def record_row(model, data, geo, t, frame, sub, tau_source="actuator"):
    W, B = geo["W"], geo["B"]
    c = data.cfrc_int[W]  # [torque(3), force(3)] parent->child, world axes, origin = subtree COM
    P = data.subtree_com[W]
    Rb = data.xmat[B].reshape(3, 3)
    A = data.xpos[B] + Rb @ geo["A_base"]
    F_c, M_c = c[3:], c[:3]
    M_A = M_c + np.cross(P - A, F_c)            # parent-on-child at the cross-shaft centre
    F_ul, M_ul = -F_c, -M_A                      # upper-on-lower
    Rbt = Rb.T
    f_p, m_p = Rbt @ F_ul, Rbt @ M_ul
    vel, acc = subtree_com_motion(model, data, geo)   # lin acc includes +g
    a_true = acc[3:] - np.array([0.0, 0.0, 9.81])
    ncon, fn = foot_contacts(model, data, geo["foot_geoms"])
    q = data.qpos[geo["qadr"]]
    qd = data.qvel[geo["dof"]]
    tau_applied = data.qfrc_actuator[geo["dof"]] if tau_source == "actuator" else data.qfrc_inverse[geo["dof"]]
    row = [t, frame, sub, *f_p, *m_p, *F_ul, *M_ul, *c[:6], *q, *qd,
           *tau_applied, *data.qfrc_constraint[geo["dof"]], *data.qfrc_passive[geo["dof"]],
           *P, *vel[3:], *a_true, *acc[:3],
           *data.qpos[0:7], *Rb.reshape(-1), *A, ncon, fn]
    assert len(row) == len(COLUMNS), (len(row), len(COLUMNS))
    # conservation: parent force = m * (a_com + g) = m * a* (object acceleration incl. gravity)
    res = F_c - geo["m_upper"] * acc[3:]
    return row, float(np.linalg.norm(res))


def finish(out_dir: Path, condition: str, rows, extra: dict, geo, dt_log):
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.array(rows, dtype=float)
    csv = out_dir / "waist_wrench.csv"
    with open(csv, "w", encoding="utf-8") as f:
        f.write(",".join(COLUMNS) + "\n")
        for r in arr:
            f.write(",".join(f"{x:.6g}" if abs(x) >= 1e-6 or x == 0 else f"{x:.3g}" for x in r) + "\n")
    F, M = arr[:, 3:6], arr[:, 6:9]
    Fw, Mw = arr[:, 9:12], arr[:, 12:15]
    i_f = int(np.argmax(np.linalg.norm(Fw, axis=1)))
    i_m = int(np.argmax(np.linalg.norm(Mw, axis=1)))
    W0 = geo["m_upper"] * 9.81
    # independent conservation check: F_c vs m * d2(subtree_com)/dt2. Policy rows (200 Hz): 3-point stencil;
    # ref_id rows use gradient(gradient(.)) accelerations (4-point stencil), so the check uses the same stencil.
    Fc = -Fw
    res_fd = None
    if len(arr) >= 5 and dt_log:
        com = arr[:, COLUMNS.index("upper_com_x_world"):COLUMNS.index("upper_com_z_world") + 1]
        if extra.get("mode") == "policy":
            a_fd = (com[2:] - 2 * com[1:-1] + com[:-2]) / dt_log ** 2
            res = np.linalg.norm(Fc[1:-1] - geo["m_upper"] * (a_fd + np.array([0, 0, 9.81])), axis=1)
        else:
            a_fd = (com[4:] - 2 * com[2:-2] + com[:-4]) / (4 * dt_log ** 2)
            res = np.linalg.norm(Fc[2:-2] - geo["m_upper"] * (a_fd + np.array([0, 0, 9.81])), axis=1)
        res_fd = {"max": float(res.max()), "p95": float(np.percentile(res, 95)), "median": float(np.median(res))}
    peaks = {
        "max_force_norm_n": float(np.linalg.norm(Fw, axis=1).max()), "max_force_time_s": float(arr[i_f, 0]),
        "max_force_body_weights": float(np.linalg.norm(Fw, axis=1).max() / W0),
        "max_moment_norm_nm": float(np.linalg.norm(Mw, axis=1).max()), "max_moment_time_s": float(arr[i_m, 0]),
        "force_min_n": {k: float(F[:, i].min()) for i, k in enumerate("xyz")},
        "force_max_n": {k: float(F[:, i].max()) for i, k in enumerate("xyz")},
        "moment_min_nm": {k: float(M[:, i].min()) for i, k in enumerate("xyz")},
        "moment_max_nm": {k: float(M[:, i].max()) for i, k in enumerate("xyz")},
        "force_mean_n": {k: float(F[:, i].mean()) for i, k in enumerate("xyz")},
        "moment_mean_nm": {k: float(M[:, i].mean()) for i, k in enumerate("xyz")},
        "lumbar_angle_min_rad": {k: float(arr[:, 21 + i].min()) for i, k in enumerate(("yaw", "roll", "pitch"))},
        "lumbar_angle_max_rad": {k: float(arr[:, 21 + i].max()) for i, k in enumerate(("yaw", "roll", "pitch"))},
        "lumbar_tau_act_absmax_nm": {k: float(np.abs(arr[:, 27 + i]).max()) for i, k in enumerate(("yaw", "roll", "pitch"))},
        "foot_normal_force_max_n": float(arr[:, -1].max()),
        "check_force_residual_object_n": extra.get("residual_force_max_n"),
        "check_force_residual_fd_n": res_fd,
    }
    man = {
        "condition": condition,
        "file": csv.name,
        "rows": int(len(arr)), "duration_s": float(arr[-1, 0] - arr[0, 0]) if len(arr) > 1 else 0.0,
        "sample_rate_hz": float(1.0 / dt_log) if dt_log else None,
        "filtering": "none",
        "columns": COLUMNS,
        "wrench_definition": {
            "quantity": "MuJoCo cfrc_int[lumbar_yaw_link]: parent (base_link) -> upper-body subtree, gravity + inertia + "
                        "constraint reactions + actuator torques included; world-aligned axes, origin at the subtree COM",
            "csv_sign": "upper body ON lower waist (cross-shaft) = -cfrc_int; at rest waist_fz = -m_upper*g",
            "csv_frame": "base_link (pelvis / lower-waist bracket) frame: +X forward, +Y left, +Z up (MJCF: left hip +Y, gravity -Z)",
            "reference_point_base_link_m": [float(x) for x in geo["A_base"]],
            "reference_point_note": "intersection of the lumbar roll and pitch joint axes (MJCF cross-shaft centre); "
                                    "moments translated there: M_A = M_com + (com - A) x F; world position per row in ref_point_*_world",
            "lumbar_joint_axes": LUMBAR_AXES_BASE,
            "serial_equivalent": "lumbar yaw -> roll -> pitch serial chain; the real parallel linkages are not modelled "
                                 "(per-axis actuator torques waist_*_tau_act are the joint torques the mechanism must transmit)",
            "tau_columns": "qfrc_actuator (PD output within forcerange), qfrc_constraint (joint limits / contacts), "
                           "qfrc_passive (damping); same sign as the joint coordinate",
            "upper_body_mass_kg": geo["m_upper"], "upper_body_bodies": 17,
        },
        "peaks": peaks,
        **extra,
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(json.dumps({"condition": condition, "rows": len(arr), "dur_s": man["duration_s"],
                      "Fmax_N": round(peaks["max_force_norm_n"], 1), "Fmax_xW": round(peaks["max_force_body_weights"], 2),
                      "Mmax_Nm": round(peaks["max_moment_norm_nm"], 1), "Fz_min": round(peaks["force_min_n"]["z"], 1),
                      "tau_absmax": {k: round(v, 1) for k, v in peaks["lumbar_tau_act_absmax_nm"].items()},
                      "res_fd_N": res_fd,
                      **{k: extra[k] for k in ("fell_at",) if k in extra}}, ensure_ascii=False))
    return man


def run_policy(args, geo_of):
    model, names, kp, kd, effort, armature, _ = build_model(None)
    geo = waist_geometry(model)
    data = mujoco.MjData(model)
    pol = s2s.OnnxPolicy(args.onnx)
    meta = pol.meta
    assert meta["joint_names"].split(",") == names
    q0 = np.zeros(len(names))
    for k, v in s2s._default_joint_pos_dict().items():
        for i, n in enumerate(names):
            if re.fullmatch(k, n):
                q0[i] = v
    alpha = np.array([0.25 * e / p for e, p in zip(effort, kp)])
    H = int(meta["observation_history"])
    dt = float(meta["control_dt"])
    T = int(meta["motion_num_frames"])
    jid = [model.joint(n).id for n in names]
    qadr_all = np.array([model.jnt_qposadr[j] for j in jid])
    dadr_all = np.array([model.jnt_dofadr[j] for j in jid])
    ctrl_adr = np.array([model.actuator(f"motor_{n}").id for n in names])
    obs_dim = len(names) * 2 + 3 + 3 + len(names) + 6
    obs_hist = np.zeros((1, H, obs_dim), np.float32)

    def obs_of(prev_action, R_ref):
        R = s2s.quat_to_mat(data.qpos[3:7])
        return np.concatenate((data.qpos[qadr_all] - q0, data.qvel[dadr_all], data.qvel[3:6],
                               -R[2, :], prev_action, s2s.mat_to_6d(R.T @ R_ref))).astype(np.float32)

    def fallen():
        R = s2s.quat_to_mat(data.qpos[3:7])
        return data.qpos[2] < 0.25 or np.arccos(np.clip(R[2, 2], -1.0, 1.0)) > 0.8

    jq, qd, bp, bq, bv, bw, nq = pol.query(obs_hist, 0)[1:]
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = bp[0]
    data.qpos[3:7] = bq[0] / np.linalg.norm(bq[0])
    data.qpos[qadr_all] = jq
    R0 = s2s.quat_to_mat(bq[0])
    data.qvel[0:3] = bv[0]
    data.qvel[3:6] = R0.T @ bw[0]
    data.qvel[dadr_all] = qd
    data.ctrl[ctrl_adr] = jq
    mujoco.mj_forward(model, data)
    mujoco.mj_rnePostConstraint(model, data)
    obs_hist[:] = obs_of(np.zeros(len(names)), R0)
    a = pol.query(obs_hist, 0)[0]
    rows, res_max = [], 0.0
    r, res = record_row(model, data, geo, data.time, 0, 0)
    rows.append(r); res_max = max(res_max, res)
    fell_at = 0 if fallen() else None
    f = 0
    while fell_at is None and f < T - 1:
        data.ctrl[ctrl_adr] = q0 + alpha * a
        for s in range(DECIMATION):
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)          # qacc / contacts consistent with the post-step state
            mujoco.mj_rnePostConstraint(model, data)
            r, res = record_row(model, data, geo, data.time, f + 1, s + 1)
            rows.append(r); res_max = max(res_max, res)
        f += 1
        if fallen():
            fell_at = f
            break
        jq, qd, bp, bq, bv, bw, nq = pol.query(obs_hist, f)[1:]
        if f >= T - 1:
            break
        obs_hist = np.concatenate((obs_hist[:, 1:], obs_of(a, s2s.quat_to_mat(bq[0]))[None, None]), 1)
        a = pol.query(obs_hist, f)[0]
    extra = {"mode": "policy", "policy": Path(args.onnx).name, "policy_iteration": meta.get("iteration"),
             "motion": meta.get("motion"), "control_frames_total": T, "fell_at": fell_at,
             "residual_force_max_n": res_max, "physics_dt_s": float(model.opt.timestep),
             "tau_source": "qfrc_actuator: the PD actuator output actually applied (within forcerange)"}
    return finish(Path(args.out_dir), args.condition, rows, extra, geo, model.opt.timestep)


def run_ref_id(args):
    model, names, kp, kd, effort, armature, scale = build_model(args.upper_mass_kg)
    geo = waist_geometry(model)
    data = mujoco.MjData(model)
    d = np.load(args.ref_npz)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0]); dt = 1.0 / fps
    jq = d["joint_pos"].astype(float); rp = d["body_pos_w"][:, 0].astype(float); rq = d["body_quat_w"][:, 0].astype(float)
    R = np.array([s2s.quat_to_mat(x) for x in rq])
    rv = s2s.gradient(rp, dt); ra = s2s.gradient(rv, dt)
    w = np.zeros_like(rp)
    w[1:-1] = np.array([s2s.so3_log(R[i + 1] @ R[i - 1].T) for i in range(1, len(rp) - 1)]) / (2 * dt)
    w[0] = s2s.so3_log(R[1] @ R[0].T) / dt; w[-1] = s2s.so3_log(R[-1] @ R[-2].T) / dt
    wd = s2s.gradient(w, dt)   # world-frame angular acceleration
    qd = s2s.gradient(jq, dt); qdd = s2s.gradient(qd, dt)
    jid = [model.joint(n).id for n in names]
    qadr_all = np.array([model.jnt_qposadr[j] for j in jid])
    dadr_all = np.array([model.jnt_dofadr[j] for j in jid])
    rows, res_max = [], 0.0
    for f in range(len(jq)):
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = rp[f]
        data.qpos[3:7] = rq[f] / np.linalg.norm(rq[f])
        data.qpos[qadr_all] = jq[f]
        data.qvel[0:3] = rv[f]
        data.qvel[3:6] = R[f].T @ w[f]                 # free joint: angular velocity in the local frame
        data.qvel[dadr_all] = qd[f]
        data.qacc[0:3] = ra[f]
        data.qacc[3:6] = R[f].T @ wd[f]
        data.qacc[dadr_all] = qdd[f]
        mujoco.mj_inverse(model, data)
        mujoco.mj_rnePostConstraint(model, data)
        r, res = record_row(model, data, geo, f * dt, f, 0, tau_source="inverse")
        rows.append(r); res_max = max(res_max, res)
    extra = {"mode": "ref_id" + ("_upper_mass_scaled" if scale else ""), "reference_npz": Path(args.ref_npz).name,
             "reference_fps": fps, "frames": int(len(jq)), "upper_mass_scale": scale,
             "residual_force_max_n": res_max, "tau_source": "qfrc_inverse: the actuator torque the reference motion requires",
             "derivatives": "root/joint velocities: central differences; accelerations: gradient(gradient(.)) (4-point stencil); "
                            "root angular velocity from so3 log of R[i+1] R[i-1]^T, angular acceleration = its central difference",
             "note": "inverse dynamics of the reference kinematics at 50 Hz: no controller, no fall; "
                     "landing transients are limited by the reference sampling"}
    return finish(Path(args.out_dir), args.condition, rows, extra, geo, dt)


def selfcheck():
    model, names, *_ = build_model(None)
    geo = waist_geometry(model)
    data = mujoco.MjData(model)
    qadr_all = np.array([model.jnt_qposadr[model.joint(n).id] for n in names])
    q0 = np.zeros(len(names))
    for k, v in s2s._default_joint_pos_dict().items():
        for i, n in enumerate(names):
            if re.fullmatch(k, n):
                q0[i] = v
    out = {"upper_mass_kg": geo["m_upper"], "total_mass_kg": float(model.body_subtreemass[0]),
           "cross_shaft_centre_base_link_m": [float(x) for x in geo["A_base"]], "checks": {}}
    rows = {}
    for label, pos, yaw in (("static", [0, 0, 0.586], 0.0), ("yaw90", [0, 0, 0.586], np.pi / 2), ("moved", [1.0, -2.0, 0.586], 0.0)):
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = pos
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        data.qpos[qadr_all] = q0
        data.ctrl[:] = q0
        mujoco.mj_forward(model, data)
        mujoco.mj_rnePostConstraint(model, data)
        r, res = record_row(model, data, geo, 0.0, 0, 0)
        rows[label] = r
        out["checks"][label] = {"waist_f_pelvis": [round(x, 3) for x in r[3:6]], "waist_m_pelvis": [round(x, 4) for x in r[6:9]],
                                "force_residual_n": res}
    pel = lambda r: np.array(r[3:9])
    out["checks"]["translation_invariant"] = bool(np.allclose(pel(rows["static"]), pel(rows["moved"]), atol=1e-9))
    out["checks"]["pelvis_frame_invariant_under_yaw"] = bool(np.allclose(pel(rows["static"]), pel(rows["yaw90"]), atol=1e-6))
    out["checks"]["rest_force_sign"] = "waist_fz < 0 (upper body pushes down on the lower waist) = %.2f N vs -m g = %.2f N" % (
        rows["static"][5], -geo["m_upper"] * 9.81)
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("policy", "ref_id"), default="policy")
    ap.add_argument("--onnx")
    ap.add_argument("--ref_npz")
    ap.add_argument("--out_dir")
    ap.add_argument("--condition", default="")
    ap.add_argument("--upper_mass_kg", type=float, default=None)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        selfcheck()
        return
    assert args.out_dir and args.condition, "--out_dir and --condition"
    if args.mode == "policy":
        assert args.onnx
        run_policy(args, None)
    else:
        assert args.ref_npz
        run_ref_id(args)


if __name__ == "__main__":
    main()
