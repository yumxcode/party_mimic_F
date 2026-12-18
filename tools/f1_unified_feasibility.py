#!/usr/bin/env python3
"""No-root-assist, framewise dynamics probe for a fixed D2 50 Hz reference.

See docs/f1_unified_report.md (H20/current blockers): distinguish R9 takeoff
from swing clearance, B9/W6 support slip, and ref6 A4/hard-ankle failures.
This is an approximate force fit at prescribed poses, NOT closed-loop proof,
a reference repair, or a replacement for any acceptance gate.

Example (CPU, no policy or training):
  python tools/f1_unified_feasibility.py --out /tmp/ref6-fit.npz --json /tmp/ref6-fit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import scipy
from scipy.optimize import lsq_linear

import f1_unified_stack as S
from f1_unified_run import SIDES, TENDONS, ankle_monitor, build_model

REF6 = S.D2 / "ref6/charleston.npz"
REF6_SHA = "55e01e0b133c2931d2bd55b211b80d85145d826b6dda83ea6ec64d7868b94ca7"
PHASES = ("flight", "left_stance", "right_stance", "double_stance")
FLIGHT_HEIGHT = 0.03  # existing geometric flight height; not a force measurement
LIMIT_TOL = 1e-6
STICK_SPEED = 1e-6
MOMENT_ARM = 0.5  # m, solely to nondimensionalize the least-squares residual


def load_qpos(path, model, names):
    """Consume source poses in double precision, not cached velocities or resampled poses."""
    with np.load(path, allow_pickle=False) as x:
        if float(x["fps"].item()) != 50:
            raise ValueError("expected a native 50 Hz fixed reference; no resampling")
        if "joint_names" in x and tuple(x["joint_names"].astype(str)) != names:
            raise ValueError("joint_names do not match D2 order")
        if "body_names" in x and (not x["body_names"].size or str(x["body_names"][0]) != "base_link"):
            raise ValueError("body 0 must be base_link")
        q, pos, quat = (np.asarray(x[k], dtype=float) for k in ("joint_pos", "body_pos_w", "body_quat_w"))
    if (q.ndim != 2 or q.shape[1] != len(names) or len(q) < 3 or pos.ndim != 3
            or pos.shape[0] != len(q) or not pos.shape[1] or pos.shape[2] != 3
            or quat.shape != (*pos.shape[:2], 4)):
        raise ValueError("expected at least 3 aligned frames of joint_pos, body_pos_w and body_quat_w")
    pos, quat = pos[:, 0], quat[:, 0]
    S.finite("reference poses", q, pos, quat)
    norm = np.linalg.norm(quat, axis=1)
    if not np.isfinite(norm).all() or np.any(norm < 1e-8):
        raise ValueError("invalid reference quaternion norm")
    qpos = np.tile(model.qpos0, (len(q), 1))
    qpos[:, :3], qpos[:, 3:7] = pos, quat / norm[:, None]
    qpos[:, [model.joint(n).qposadr[0] for n in names]] = q
    return qpos


def centered_differences(model, qpos, dt):
    """Both increments at the center pose (world translation, local angular velocity)."""
    vel, acc = (np.empty((len(qpos) - 2, model.nv)) for _ in range(2))
    back, ahead = np.empty(model.nv), np.empty(model.nv)
    for i, (prev, center, nxt) in enumerate(zip(qpos, qpos[1:], qpos[2:])):
        mj.mj_differentiatePos(model, back, dt, center, prev)
        mj.mj_differentiatePos(model, ahead, dt, center, nxt)
        vel[i] = (ahead - back) / 2
        acc[i] = (ahead + back) / dt
    return vel, acc


def pyramid(mu):
    """Rows span the MuJoCo-style diamond |fx|+|fy| <= mu*fz, fz >= 0."""
    return np.array([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]])


def bounded_fit(matrix, target, scale, low, high):
    """Positive residual is unbalanced demand, never a force applied to the model."""
    if matrix.shape[1] == 0:
        return np.empty(0), target.copy()
    result = lsq_linear(matrix / scale[:, None], target / scale, bounds=(low, high),
                        method="bvls", tol=1e-10)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"force fit failed: {result.message}")
    # BVLS can drift outside an active bound by roundoff. Recompute the raw
    # residual from the same bound-respecting solution reported to the caller.
    x = np.clip(result.x, low, high)
    return x, target - matrix @ x


def internal_limits(model, names, dofs):
    """Read scalar joint and fixed tendon coordinates and their generalized gradients."""
    joint_ids = [model.joint(n).id for n in names]
    gradient = np.eye(model.nv)[dofs]
    tendon_gradient = np.zeros((model.ntendon, model.nv))
    tendon_ids = [model.tendon(n).id for n in TENDONS]
    ankle_monitor(model)  # validate D2 diamond IDs, coefficients and bounds
    for i, tid in enumerate(tendon_ids):
        wraps = slice(model.tendon_adr[tid], model.tendon_adr[tid] + model.tendon_num[tid])
        tendon_gradient[i, model.jnt_dofadr[model.wrap_objid[wraps]]] = model.wrap_prm[wraps]
    return (model.jnt_qposadr[joint_ids], np.vstack((gradient, tendon_gradient)),
            np.vstack((model.jnt_range[joint_ids], model.tendon_range[tendon_ids])),
            np.r_[model.jnt_limited[joint_ids], model.tendon_limited[tendon_ids]].astype(bool))


def diagnose(model, qpos, names, contact_height, friction=None):
    """Fit ground-only root balance and separately fit all equations with bounded motors."""
    if not 0 <= contact_height <= FLIGHT_HEIGHT:
        raise ValueError("contact height must be in [0, 0.03] m")
    if friction is not None and (not np.isfinite(friction) or friction < 0):
        raise ValueError("friction must be finite and nonnegative")

    dofs = np.array([model.joint(n).dofadr[0] for n in names])
    motors = np.array([model.actuator(f"motor_{n}").id for n in names])
    joints = np.array([model.joint(n).id for n in names])
    if (model.nv != 6 + len(names) or not np.array_equal(np.sort(dofs), np.arange(6, model.nv))
            or model.nu != len(names) or not np.all(model.actuator_forcelimited[motors])
            or not np.all(model.jnt_actfrclimited[joints])
            or not np.all(model.actuator_trntype[motors] == mj.mjtTrn.mjTRN_JOINT)
            or not np.array_equal(model.actuator_trnid[motors, 0], joints)
            or not np.all(model.actuator_gear[motors, 0] == 1)):
        raise ValueError("expected only bounded D2 unit-gear joint motors, no root actuator")
    a = model.actuator_forcerange[motors]
    j = model.jnt_actfrcrange[joints]
    torque_lo, torque_hi = np.maximum(a[:, 0], j[:, 0]), np.minimum(a[:, 1], j[:, 1])
    motor_map = np.eye(model.nv)[:, dofs]
    qa, limit_map, limits, limited = internal_limits(model, names, dofs)
    dry = model.dof_frictionloss[dofs]
    root = model.body("base_link").id
    ground = model.geom("terrain").id
    corners = [model.geom(f"{side}_ankle_roll_sphere{i}").id for side in SIDES for i in range(4)]
    if not np.all(model.geom_type[corners] == mj.mjtGeom.mjGEOM_SPHERE):
        raise ValueError("expected the eight D2 sole spheres")
    # Geom-priority rule; equal priority uses the larger sliding coefficient.
    gp, cp = model.geom_priority[ground], model.geom_priority[corners]
    gm, cm = model.geom_friction[ground, 0], model.geom_friction[corners, 0]
    mu = np.where(cp > gp, cm, np.where(cp < gp, gm, np.maximum(cm, gm)))
    if friction is not None:
        mu[:] = friction
    rays = np.stack([pyramid(k) for k in mu])
    weight = float(model.body_subtreemass[root] * abs(model.opt.gravity[2]))
    scale = weight * np.r_[np.ones(3), np.full(model.nv - 3, MOMENT_ARM)]
    data = mj.MjData(model)
    jq, required = np.empty((3, model.nv)), np.empty(model.nv)
    vel, acc = centered_differences(model, qpos, S.DT)
    rows = []
    for f, (pose, v, dv) in enumerate(zip(qpos[1:-1], vel, acc), 1):
        data.qpos[:], data.qvel[:] = pose, v
        # Compute FK, M, bias and smooth passive forces. Do NOT use qfrc_constraint,
        # inverse dynamics contacts, control, qfrc_applied, or any simulated rollout.
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        mj.mj_mulM(model, data, required, dv)
        demand = required + data.qfrc_bias - data.qfrc_passive

        points = data.geom_xpos[corners].copy()
        points[:, 2] -= model.geom_size[corners, 0]
        eligible = points[:, 2] <= contact_height
        active = np.flatnonzero(eligible)
        stance = eligible.reshape(2, 4).any(axis=1)
        phase = PHASES[int(stance[0]) + 2 * int(stance[1])]
        point_speed = np.empty((len(corners), 3))
        contact_map = np.zeros((model.nv, len(active) * 4))
        index = 0
        for i, (point, gid) in enumerate(zip(points, corners)):
            mj.mj_jac(model, data, jq, None, point, model.geom_bodyid[gid])
            point_speed[i] = jq @ v
            if eligible[i]:
                contact_map[:, index:index + 4] = jq.T @ rays[i].T
                index += 4

        # Hard position margins are independent of force-fit quality. Ideal inward
        # reactions at the stops are a local relaxation of D2's compliant limits.
        coords = np.r_[pose[qa], limit_map[len(names):, dofs] @ pose[qa]]
        gaps_lo, gaps_hi = coords - limits[:, 0], limits[:, 1] - coords
        margin = np.minimum(gaps_lo, gaps_hi)
        at_lo, at_hi = limited & (gaps_lo <= LIMIT_TOL), limited & (gaps_hi <= LIMIT_TOL)
        stop_map = np.column_stack((limit_map[at_lo].T, -limit_map[at_hi].T))
        moving = abs(v[dofs]) > STICK_SPEED
        kinetic = np.where(moving, -np.sign(v[dofs]) * dry, 0.)
        static = ~moving & (dry > 0)
        total = np.column_stack((contact_map, motor_map, stop_map, motor_map[:, static]))
        ncorner = contact_map.shape[1]
        nstop = stop_map.shape[1]
        low = np.r_[np.zeros(ncorner), torque_lo, np.zeros(nstop), -dry[static]]
        high = np.r_[np.full(ncorner, np.inf), torque_hi, np.full(nstop, np.inf), dry[static]]
        try:
            _, base_only = bounded_fit(contact_map[:6], demand[:6], scale[:6], 0., np.inf)
            solution, residual = bounded_fit(total, demand - motor_map @ kinetic, scale, low, high)
        except RuntimeError as exc:
            raise RuntimeError(f"reference frame {f}: {exc}") from exc
        force = np.zeros_like(points)
        force[active] = np.einsum("ij,ijk->ik", solution[:ncorner].reshape(-1, 4), rays[active])
        tau = solution[ncorner:ncorner + len(names)]
        stop = solution[ncorner + len(names):ncorner + len(names) + nstop]
        reaction = np.zeros_like(margin)
        reaction[at_lo] += stop[:at_lo.sum()]
        reaction[at_hi] -= stop[at_lo.sum():]
        dry_fit = kinetic.copy()
        dry_fit[static] = solution[ncorner + len(names) + nstop:]
        rows.append(dict(frame=f, time_s=f * S.DT, phase=phase, corner_available=eligible,
                         geometric_flight_3cm=bool(np.all(points[:, 2] > FLIGHT_HEIGHT)),
                         corner_xyz_m=points, corner_velocity_mps=point_speed, corner_force_N=force,
                         com_xyz_m=data.subtree_com[root].copy(), qpos=pose, qvel=v, qacc=dv,
                         joint_margin_rad=margin[:len(names)], tendon_margin_rad=margin[len(names):],
                         actuator_torque_Nm=tau, limit_reaction_Nm=reaction, dry_friction_Nm=dry_fit,
                         demand=demand, residual=residual, base_only_residual=base_only))
    trace = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    trace.update(joint_names=np.asarray(names), joint_dof_idx=dofs, tendon_names=np.asarray(TENDONS),
                 corner_names=np.asarray([model.geom(g).name for g in corners]), friction=mu,
                 torque_lo_Nm=torque_lo, torque_hi_Nm=torque_hi, residual_scale=scale,
                 body_weight_N=weight)
    return trace


def summarize(trace):
    """Summarize residual magnitudes without declaring a pass or conflating N and Nm."""
    r, b = trace["residual"], trace["base_only_residual"]
    costs = dict(force_N=np.linalg.norm(r[:, :3], axis=1), moment_Nm=np.linalg.norm(r[:, 3:6], axis=1),
                 joint_max_Nm=abs(r[:, 6:]).max(axis=1), base_only_force_N=np.linalg.norm(b[:, :3], axis=1),
                 base_only_moment_Nm=np.linalg.norm(b[:, 3:], axis=1))
    margin = np.c_[trace["joint_margin_rad"], trace["tendon_margin_rad"]]

    def stats(idx):
        out = dict(frames=len(idx))
        if len(idx):
            out.update(position_limit_violating_frames=int(np.any(margin[idx] < -LIMIT_TOL, axis=1).sum()),
                       min_position_margin_rad=float(margin[idx].min()),
                       residual={k: dict(p50=float(np.median(v[idx])), p90=float(np.percentile(v[idx], 90)),
                                         max=float(v[idx].max()), worst_frame=int(trace["frame"][idx[np.argmax(v[idx])]]))
                                 for k, v in costs.items()})
        return out

    def regions(labels, keep):
        changes = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
        return [dict(label=labels[lo].item(), start_frame=int(trace["frame"][lo]),
                     end_frame_exclusive=int(trace["frame"][hi - 1] + 1),
                     **stats(np.arange(lo, hi))) for lo, hi in zip(changes[:-1], changes[1:]) if keep(labels[lo])]

    phase = trace["phase"]
    return dict(by_phase={p: stats(np.flatnonzero(phase == p)) for p in PHASES},
                phase_regions=regions(phase, lambda _: True),
                geometric_flight_3cm_regions=regions(trace["geometric_flight_3cm"], bool))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref-npz", type=Path, default=REF6, help="native 50 Hz PartyMimic NPZ (default: pinned D2 ref6)")
    parser.add_argument("--out", type=Path, required=True, help="raw frame-aligned *.npz output")
    parser.add_argument("--json", type=Path, required=True, help="phase/region summary *.json output")
    parser.add_argument("--contact-height-m", type=float, default=.01, help="corner-bottom eligibility tolerance (default 0.01)")
    parser.add_argument("--friction", type=float, help="override nominal D2 sliding coefficient for sensitivity analysis")
    args = parser.parse_args(argv)
    if args.out.suffix != ".npz" or args.json.suffix != ".json":
        parser.error("expected --out *.npz and --json *.json")
    inputs = {p.resolve() for p in (args.ref_npz, REF6, S.XML)}
    outputs = {p.resolve() for p in (args.out, args.json)}
    if len(outputs) != 2 or outputs & inputs:
        parser.error("output paths overlap inputs or each other")
    try:
        ref_hash = S.sha256(args.ref_npz)
        if args.ref_npz.resolve() == REF6.resolve() and ref_hash != REF6_SHA:
            raise ValueError("pinned ref6 NPZ digest mismatch")
        model = build_model()  # same pinned XML, armatures and bounded actuators as fixed CPU replay
        names, *_ = S.tables()
        qpos = load_qpos(args.ref_npz, model, names)
        trace = diagnose(model, qpos, names, args.contact_height_m, args.friction)
        S.finite("diagnostic outputs", *(v for v in trace.values() if np.asarray(v).dtype.kind == "f"))
        report = dict(schema_version=1, reference=str(args.ref_npz), raw_npz=str(args.out),
                      sha256=dict(reference=ref_hash, xml=S.XML_SHA), versions=dict(mujoco=mj.__version__,
                      numpy=np.__version__, scipy=scipy.__version__), fps=50, source_frames=len(qpos),
                      excluded_endpoint_frames=[0, len(qpos) - 1], contact_height_m=args.contact_height_m,
                      friction_by_corner=trace["friction"].tolist(), body_weight_N=trace["body_weight_N"],
                      moment_arm_for_residual_weight_m=MOMENT_ARM, position_limit_tolerance_rad=LIMIT_TOL,
                      context="docs/f1_unified_report.md: R9 contact vs clearance, B9/W6 slip, ref6 A4/hard diamond",
                      residual_convention="demand minus fitted forces; root xyz world N, root moment local about free joint Nm, then model DOF order Nm",
                      base_only="minimum weighted root residual using only admissible contact forces; no joint equations",
                      limitations=["Framewise fixed-path force fit; residuals are not applied root forces and small residuals are not closed-loop evidence.",
                                   "Centered 50 Hz differences, no smoothing or impacts; transition frames can be dominated by discretization.",
                                   "Eligible sphere-bottom contacts use a unilateral friction pyramid, not stick/slip, complementarity, penetration or collision feasibility. Check corner heights and speeds separately.",
                                   "Flight means no eligible corner, not measured unloading; geometric >3 cm is separately listed (no duration filter).",
                                   "Nominal D2 model only; bounded independent torques, ideal inward stop reactions and simple Coulomb joint friction approximate PD and MuJoCo's compliant constraints. Check joint and tendon pose margins independently."])
        report.update(summarize(trace))
        for path in (args.out, args.json):
            path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **trace)
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"diagnostic failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
