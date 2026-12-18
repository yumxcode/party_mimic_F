#!/usr/bin/env python3
"""Frozen-trace CPU shooting around one fixed-reference D2 run takeoff.

Example (repository root; on ucloud use its MuJoCo Python):
  python tools/f1_d2_takeoff_shoot.py --trace /scratch/run/trace.npz \
    --sim /scratch/run/sim.json --reference /exact/fixed/run.npz \
    --out /scratch/run/takeoff.json

Inputs come from f1_unified_run.py (unprojected, native 50 Hz). Use the same
MuJoCo version that recorded the trace. No inference, SciPy, GPU or rendering
is needed here. Choose --flight-start to pin a reference event; otherwise use
the first complete event that fits. --horizon counts actions (10–20); the
initial state is the recorded frame immediately before the reference event.
JSON contains the audit, objective, trial log and aligned per-step series.
A completed search does not certify tracking, feasibility or release a teacher.

Local reproducibility sample: use the unchanged D2 H10 weights from
work/d2/final/12000.onnx, extracting the external-goal actor exactly as in
tests/test_f1_unified_tracker.py (old-artefact test). Record with
f1_unified_run.py on the LAFAN_run_moderate_s2_weichai_f1_29.npz clip in
data/testsets/f1_run_accept_e1b/
and use --flight-start 25 --horizon 16 --seed 0 --budget 192 --bound-rad .15.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import mujoco as mj
import numpy as np

import f1_unified_run as R
import f1_unified_stack as S


GEOM_Z = .03
PARITY_QPOS, PARITY_QVEL = 1e-8, 1e-7
AXES = ("hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
SCALES = dict(joint=.25, root_xyz=.10, root_angle=.35, clearance=.03,
              takeoff_vz=1., limit=.01)
WEIGHTS = dict(joint=1., root_xyz=1., root_angle=.5, clearance=2.,
               takeoff_vz=.5, limit=10., correction=.05)


def spans(mask, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= minimum]


def load(trace, sim, reference):
    report = json.loads(sim.read_text())
    sha = S.sha256(reference)
    provenance = report.get("sha256", {})
    if (report.get("complete") is not True or report.get("project_ankle_target", False) is not False
            or {"error", "output_error"} & report.keys() or provenance.get("reference") != sha
            or provenance.get("xml") != S.XML_SHA or not provenance.get("onnx")):
        raise ValueError("expected complete raw fixed replay for this reference and D2 model")
    ref, info = S.load_reference(reference)
    n = info["frames_total"]
    if info["source_fps"] != 50 or any(report.get(k) != n for k in ("frames_total", "frames_played")):
        raise ValueError("expected a complete native 50 Hz rollout and reference")
    names, _, _, q0, scale = S.tables()
    with np.load(trace, allow_pickle=False) as z:
        expected = dict(frames=np.arange(n), fps=50, joint_names=names, ref_q=ref["q"],
                        ref_root_pos=ref["root_p"], ref_root_quat=ref["root_quat"])
        for k, value in expected.items():
            if not np.array_equal(z[k], value):
                raise ValueError(f"trace {k} does not match the fixed replay contract")
        x = {}
        for k, shape in dict(time=(n,), qpos=(n, S.J+7), qvel=(n, S.J+6), actions=(n, S.J)).items():
            a = z[k]
            if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                raise ValueError(f"invalid trace {k}: expected finite numeric {shape}")
            x[k] = a
        if not np.allclose(x["time"], np.arange(n)*S.DT, rtol=0., atol=1e-8):
            raise ValueError("trace clock mismatch")
        x["target"] = q0 + scale*x["actions"]
        for k in ("target_q", "applied_target_q"):
            if k in z and not np.allclose(z[k], x["target"], rtol=0., atol=1e-10):
                raise ValueError(f"trace {k} disagrees with frozen D2 raw PD targets")
    return x, ref, dict(trace=S.sha256(trace), sim=S.sha256(sim), reference=sha,
                        actor=provenance["onnx"], xml=S.XML_SHA)


def two_sided(value, ranges):
    return np.minimum(value-ranges[:, 0], ranges[:, 1]-value)


class Plant:
    def __init__(self):
        m = self.m = R.build_model()
        self.names = S.tables()[0]
        joints = [m.joint(n).id for n in self.names]
        self.qa, self.va = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.ca = [m.actuator(f"motor_{n}").id for n in self.names]
        if (m.nu != S.J or not np.all(m.actuator_trntype[self.ca] == mj.mjtTrn.mjTRN_JOINT)
                or not np.array_equal(m.actuator_trnid[self.ca, 0], joints)
                or not np.all(m.actuator_forcelimited[self.ca]) or not np.all(m.jnt_limited[joints])):
            raise ValueError("expected exclusively force-limited D2 joint actuators, no root actuator")
        self.force_range = m.actuator_forcerange[self.ca]
        self.joint_range = m.jnt_range[joints]
        self.delta_idx = [self.names.index(f"{s}_{j}_joint") for s in R.SIDES for j in AXES]
        self.ankle = R.ankle_monitor(m)
        self.feet = np.array([[m.geom(f"{s}_ankle_roll_sphere{i}").id for i in range(4)] for s in R.SIDES])
        self.ground = m.geom("terrain").id
        self.fk = mj.MjData(m)
        mj.mj_kinematics(m, self.fk)
        if (not np.all(m.geom_type[self.feet] == mj.mjtGeom.mjGEOM_SPHERE)
                or m.geom_type[self.ground] != mj.mjtGeom.mjGEOM_PLANE
                or not np.allclose(self.fk.geom_xmat[self.ground].reshape(3, 3)[:, 2], [0, 0, 1])):
            raise ValueError("expected D2 foot spheres and horizontal terrain plane")
        self.ground_z = self.fk.geom_xpos[self.ground, 2]
        self.radii = m.geom_size[self.feet, 0]
        self.state_type = mj.mjtState.mjSTATE_INTEGRATION

    def clearance(self, qpos):
        self.fk.qpos[:] = qpos
        mj.mj_kinematics(self.m, self.fk)
        return (self.fk.geom_xpos[self.feet, 2] - self.radii - self.ground_z).min(axis=1)

    def reference(self, ref):
        qpos = np.tile(self.m.qpos0, (len(ref["q"]), 1))
        qpos[:, :3], qpos[:, 3:7], qpos[:, self.qa] = ref["root_p"], ref["root_quat"], ref["q"]
        return qpos, np.stack([self.clearance(q) for q in qpos])

    def step(self, d):
        t = d.time + self.m.opt.timestep
        mj.mj_step(self.m, d)
        if (abs(d.time-t) > 1e-9 or not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.qacc))
                or np.any(d.warning.number[int(mj.mjtWarning.mjWARN_BADQPOS):])):
            raise RuntimeError("MuJoCo state invalid or auto-reset")

    def recover(self, x, start):
        # Runner traces do not serialize solver warmstart. Rebuild from frozen
        # actions, verify the recorded prefix, then seed from recorded qpos/qvel.
        m, d = self.m, mj.MjData(self.m)
        d.qpos[:], d.qvel[:], d.time = x["qpos"][0], x["qvel"][0], x["time"][0]
        d.ctrl[self.ca] = d.qpos[self.qa]
        errs = np.zeros(2)
        for f in range(start+1):
            mj.mj_forward(m, d)  # same call/order as f1_unified_run.replay
            errs = np.maximum(errs, [abs(d.qpos-x["qpos"][f]).max(), abs(d.qvel-x["qvel"][f]).max()])
            if np.any(errs > [PARITY_QPOS, PARITY_QVEL]):
                raise ValueError(f"frozen prefix replay diverged at frame {f}: qpos/qvel {errs.tolist()}; "
                                 "use the original MuJoCo version and raw D2 trace")
            if f < start:
                d.ctrl[self.ca] = x["target"][f]
                for _ in range(S.SUBSTEPS):
                    self.step(d)
        d.qpos[:], d.qvel[:], d.time = x["qpos"][start], x["qvel"][start], x["time"][start]
        d.qfrc_applied[:] = 0.
        d.xfrc_applied[:] = 0.
        state = np.empty(mj.mj_stateSize(m, self.state_type))
        mj.mj_getState(m, d, state, self.state_type)
        return state, errs

    def roll(self, state, frozen, delta):
        m, d = self.m, mj.MjData(self.m)
        mj.mj_setState(m, d, state, self.state_type)
        target = frozen.copy()
        target[:, self.delta_idx] += delta
        qpos, qvel, time, sole, tend, jnt = [], [], [], [], [], []
        forces, torques, contacts, loads = [], [], [], []

        def sample():
            qpos.append(d.qpos.copy()); qvel.append(d.qvel.copy()); time.append(d.time)
            sole.append(self.clearance(d.qpos)); tend.append(self.ankle(d.qpos)[1])
            jnt.append(two_sided(d.qpos[self.qa], self.joint_range))

        sample()
        feet_side = {gid: side for side in range(2) for gid in self.feet[side]}
        wrench = np.zeros(6)
        for k, u in enumerate(target):
            if k:
                mj.mj_forward(m, d)
            d.ctrl[self.ca] = u
            for _ in range(S.SUBSTEPS):
                self.step(d)
                # mj_step populates forces/contacts at the source state, not at the integrated pose.
                forces.append(d.actuator_force[self.ca].copy())
                torques.append(d.qfrc_actuator[self.va].copy())
                count, load = np.zeros(2, int), np.zeros(2)
                for i in range(d.ncon):
                    c = d.contact[i]
                    other = c.geom2 if c.geom1 == self.ground else c.geom1 if c.geom2 == self.ground else -1
                    if other in feet_side and c.efc_address >= 0:
                        mj.mj_contactForce(m, d, i, wrench)
                        count[feet_side[other]] += 1
                        load[feet_side[other]] += wrench[0]
                contacts.append(count); loads.append(load)
                sample()
        target_qpos = np.tile(qpos[0], (len(target), 1))
        target_qpos[:, self.qa] = target
        return {k: np.asarray(v) for k, v in dict(qpos=qpos, qvel=qvel, time_s=time,
                    sole_m=sole, ankle_margin_rad=tend, joint_margin_rad=jnt, target_rad=target,
                    delta_rad=delta, target_ankle_margin_rad=[self.ankle(q)[1] for q in target_qpos],
                    source_actuator_force=forces, source_joint_torque_nm=torques,
                    source_ground_contacts=contacts, source_normal_load_n=loads).items()}


def costs(y, plant, refq, refv, sole, event_len, bound, pre=1):
    q = y["qpos"][S.SUBSTEPS::S.SUBSTEPS]
    jerr = q[:, plant.qa] - refq[1:, plant.qa]
    perr = q[:, :3] - refq[1:, :3]
    dot = np.abs((q[:, 3:7] * refq[1:, 3:7]).sum(axis=1))
    dot /= np.linalg.norm(q[:, 3:7], axis=1) * np.linalg.norm(refq[1:, 3:7], axis=1)
    angle = 2*np.arccos(np.clip(dot, 0, 1))
    z = y["sole_m"][pre*S.SUBSTEPS::S.SUBSTEPS].min(axis=1)[:event_len]
    vz = y["qvel"][pre*S.SUBSTEPS, 2]
    # Match the unchanged clearance profile on the reference flight interval,
    # not just loss of normal force or raising one foot.
    mean = lambda a: float(np.mean(np.square(a)))
    limit = min(y["ankle_margin_rad"][1:].min(), y["joint_margin_rad"][1:].min())
    raw = dict(joint=mean(jerr), root_xyz=mean(perr), root_angle=mean(angle),
               clearance=mean(z-sole[pre:pre+event_len].min(axis=1)), takeoff_vz=float((vz-refv[pre, 2])**2),
               limit=float(min(0., limit)**2), correction=mean(y["delta_rad"] / bound))
    parts = {k: WEIGHTS[k]*v/SCALES.get(k, 1.)**2 for k, v in raw.items()}
    return dict(total=sum(parts.values()), tracking=sum(parts[k] for k in ("joint", "root_xyz", "root_angle")),
                weighted=parts, joint_rmse_rad=raw["joint"]**.5, root_xyz_rmse_m=raw["root_xyz"]**.5,
                root_orientation_rmse_rad=raw["root_angle"]**.5, takeoff_root_vz_mps=float(vz))


def summarize(y, plant, start, event_len, pre=1):
    s = S.SUBSTEPS
    air = y["sole_m"].min(axis=1) > GEOM_Z
    sub = spans(air, 1)
    frame = spans(air[::s], 2)
    target = slice(pre*s, (event_len+pre)*s, s)
    effort = two_sided(y["source_actuator_force"], plant.force_range)
    margin = y["ankle_margin_rad"]
    rotations = S.ref.quat_to_mat(y["qpos"][:, 3:7])
    return dict(flight_frame_spans=[[start+a, start+b] for a, b in frame],
                flight_substep_spans=[[a, b] for a, b in sub],
                flight_left_censored=bool(air[0]), flight_right_censored=bool(air[-1]),
                longest_sampled_flight_ms=max(((b-a)*1000*S.DT/s for a, b in sub), default=0.),
                reference_event_geometry_overlap_frames=int(air[target].sum()),
                aligned_stance_to_flight=aligned_takeoff(y, event_len, pre),
                reference_event_min_clearance_margin_m=float(y["sole_m"][target].min()-GEOM_Z),
                reference_event_peak_both_feet_clearance_m=float(y["sole_m"][target].min(axis=1).max()),
                initial_both_feet_clearance_m=float(y["sole_m"][0].min()),
                minimum_root_z_m=float(y["qpos"][:, 2].min()),
                maximum_root_tilt_rad=float(np.max(np.arccos(np.clip(rotations[:, 2, 2], -1, 1)))),
                ankle_min_margin_rad=float(margin.min()), ankle_min_by_tendon_rad=margin.min(axis=0).tolist(),
                violating_ankle_poststeps=int((margin[1:] < 0).any(axis=1).sum()),
                joint_min_margin_rad=float(y["joint_margin_rad"].min()),
                joint_min_by_joint_rad=y["joint_margin_rad"].min(axis=0).tolist(),
                violating_joint_poststeps=int((y["joint_margin_rad"][1:] < 0).any(axis=1).sum()),
                target_ankle_min_margin_rad=float(y["target_ankle_margin_rad"].min()),
                actuator_min_force_headroom_nm=float(effort.min()),
                actuator_min_force_headroom_by_joint_nm=effort.min(axis=0).tolist(),
                saturated_actuator_substeps=int((effort <= 1e-6).any(axis=1).sum()),
                peak_abs_joint_torque_nm=abs(y["source_joint_torque_nm"]).max(axis=0).tolist())


def aligned_takeoff(y, event_len, pre=1):
    # Evidence, not a gate: starting below the geometry threshold with a loaded
    # floor contact, then continuously above it over the reference flight sample
    # interval. Contacts/forces are only available on source samples.
    s = S.SUBSTEPS
    first, last = pre*s, (pre+event_len-1)*s
    air = y["sole_m"].min(axis=1) > GEOM_Z
    return bool(not air[0] and np.any(y["source_normal_load_n"][:first].sum(axis=1) > 5.)
                and air[first:last+1].all()
                and not y["source_ground_contacts"][first:last+1].any())


def shoot(x, ref, horizon, pin, budget, bound, seed, pre=1):
    plant = Plant()
    refq, sole = plant.reference(ref)
    air = sole.min(axis=1) > GEOM_Z
    events = [(a, b) for a, b in spans(air, 2) if a and b < len(air)]
    eligible = [(a, b) for a, b in events if a>=pre and a-pre+horizon < len(air) and b <= a-pre+horizon]
    choices = [(a, b) for a, b in eligible if pin is None or pin == a]
    if not choices:
        raise ValueError(f"no requested complete reference flight fitting horizon; eligible starts: "
                         f"{[a for a, _ in eligible]}")
    a, b = choices[0]
    start, end, event_len = a-pre, a-pre+horizon, b-a
    win = slice(start, end+1)
    state, prefix = plant.recover(x, start)
    frozen = x["target"][start:end]
    args = plant, refq[win], ref["root_v"][win], sole[win], event_len, bound, pre
    # Block 0 applies the last pre-flight action. Blocks 1–2 cover the remaining ticks.
    blocks = np.r_[np.zeros(pre, dtype=int), 1+np.floor(2*np.arange(horizon-pre)/(horizon-pre)).astype(int)]
    best_params = np.zeros((3, len(plant.delta_idx)))
    baseline = plant.roll(state, frozen, best_params[blocks])
    sample = slice(None, None, S.SUBSTEPS)
    err = [float(abs(baseline[k][sample] - x[k][win]).max()) for k in ("qpos", "qvel")]
    if np.any(np.asarray(err) > [PARITY_QPOS, PARITY_QVEL]):
        raise ValueError(f"zero-delta replay does not match frozen recorded window: qpos/qvel {err}")
    best, base_cost = baseline, costs(baseline, *args)
    best_cost, best_trial = base_cost, 0
    rng = np.random.default_rng(seed)
    def trial_row(trial, y, c, improved):
        air = y["sole_m"][sample].min(axis=1) > GEOM_Z
        return dict(trial=trial, total=c["total"], tracking=c["tracking"], improved=improved,
                    has_geometry_flight=bool(spans(air, 2)), reference_overlap_frames=int(air[pre:pre+event_len].sum()),
                    aligned_stance_to_flight=aligned_takeoff(y, event_len, pre),
                    minimum_measured_margin_rad=float(min(y["ankle_margin_rad"].min(), y["joint_margin_rad"].min())))

    trial_log = [trial_row(0, baseline, base_cost, True)]
    best_aligned = (0, baseline, base_cost) if trial_log[0]["aligned_stance_to_flight"] else None
    for trial in range(1, budget):
        if trial % 5 == 0:
            params = rng.uniform(-bound, bound, best_params.shape)
        else:
            sigma = bound*(.55-.45*trial/budget)
            params = np.clip(best_params + rng.normal(0., sigma, best_params.shape), -bound, bound)
        try:
            y = plant.roll(state, frozen, params[blocks])
        except RuntimeError as exc:
            trial_log.append(dict(trial=trial, error=str(exc)))
            continue
        c = costs(y, *args)
        improved = c["total"] < best_cost["total"]
        if improved:
            best, best_cost, best_params, best_trial = y, c, params, trial
        row = trial_row(trial, y, c, improved)
        trial_log.append(row)
        if row["aligned_stance_to_flight"] and (best_aligned is None or c["total"] < best_aligned[2]["total"]):
            best_aligned = (trial, y, c)

    def audit(y, c):
        return dict(cost=c, physical=summarize(y, plant, start, event_len, pre),
                    series={k: v.tolist() for k, v in y.items()})

    return dict(kind="D2_takeoff_shooting_diagnostic_only", no_root_assist=True,
                window=dict(start=start, end_inclusive=end, horizon_actions=horizon,
                            reference_flight_start=a, reference_flight_end_exclusive=b,
                            eligible_reference_flight_starts=[i for i, _ in eligible]),
                measurement=dict(geometry_threshold_m=GEOM_Z, minimum_flight_control_samples=2,
                                 control_dt_s=S.DT, physics_dt_s=plant.m.opt.timestep,
                                 physics_samples_include_initial=True, source_series_exclude_terminal=True,
                                 flight_substep_indices_relative_to_window=True, spans_end_exclusive=True,
                                 aligned_stance_to_flight_definition="initial not above threshold; >5 N summed "
                                 "foot normal load before first reference flight sample; both soles continuously "
                                 "above threshold and zero active foot-floor contacts through last reference flight sample"),
                parity=dict(prefix_max_abs_qpos_qvel=prefix.tolist(), zero_delta_max_abs_qpos_qvel=err,
                            tolerance_qpos_qvel=[PARITY_QPOS, PARITY_QVEL]),
                search=dict(seed=seed, trials=trial_log, best_trial=best_trial, bound_rad=bound,
                            correction_joint_names=[plant.names[i] for i in plant.delta_idx],
                            block_by_action=blocks.tolist(), best_blocks_rad=best_params.tolist(),
                            successful_simulations=sum("error" not in t for t in trial_log),
                            trials_with_any_geometry_flight=sum(t.get("has_geometry_flight", False) for t in trial_log),
                            trials_with_aligned_stance_to_flight=sum(t.get("aligned_stance_to_flight", False) for t in trial_log),
                            objective_scales=SCALES, objective_weights=WEIGHTS),
                joints=plant.names, tendons=R.TENDONS, force_range_nm=plant.force_range.tolist(),
                reference=dict(sole_m=sole[win].tolist(), qpos=refq[win].tolist(),
                               ankle_margin_rad=[plant.ankle(q)[1].tolist() for q in refq[win]],
                               takeoff_root_vz_mps=float(ref["root_v"][a, 2])),
                baseline=audit(baseline, base_cost), optimized=audit(best, best_cost),
                best_aligned_trial=None if best_aligned is None else best_aligned[0],
                best_aligned_alternative=(audit(*best_aligned[1:]) if best_aligned is not None
                                          and best_aligned[0] not in (0, best_trial) else None))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("trace", "sim", "reference", "out"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--flight-start", type=int, help="first native 50 Hz frame of the pinned reference flight")
    p.add_argument("--horizon", type=int, choices=range(10, 31), default=16)
    p.add_argument("--preflight-actions", type=int, default=1)
    p.add_argument("--budget", type=int, default=192, help="rollouts including baseline, 1–1024")
    p.add_argument("--bound-rad", type=float, default=.15, help="max absolute correction, (0, 0.35] rad")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if not (1 <= a.budget <= 1024 and 0 < a.bound_rad <= .35 and a.seed >= 0 and 0<a.preflight_actions<a.horizon):
        p.error("invalid budget, correction bound or seed")
    if a.out.exists() or a.out.resolve() in {a.trace.resolve(), a.sim.resolve(), a.reference.resolve()}:
        p.error("choose a new output path")
    try:
        x, ref, hashes = load(a.trace, a.sim, a.reference)
        result = shoot(x, ref, a.horizon, a.flight_start, a.budget, a.bound_rad, a.seed, a.preflight_actions)
        result.update(sha256=hashes, environment=dict(mujoco=mj.__version__, numpy=np.__version__,
                                                    python=platform.python_version(), platform=platform.platform()))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x") as f:
            json.dump(result, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        p.exit(1, f"takeoff diagnostic: {exc}\n")
    print(json.dumps(dict(out=str(a.out), reference_flight_start=result["window"]["reference_flight_start"],
                          best_trial=result["search"]["best_trial"],
                          baseline=result["baseline"]["cost"]["total"], optimized=result["optimized"]["cost"]["total"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
