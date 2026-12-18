#!/usr/bin/env python3
r"""Diagnostic full-stride CEM on a preserved native-50-Hz D2 fixed replay.

  python tools/f1_d2_cycle_opt.py --trace trace.npz --sim sim.json \
    --reference preserved_run.npz --budget 65 --seed 0 --out cycle.json

Use the same MuJoCo version as the original unprojected f1_unified_run.py
replay. No actor inference, root assistance, retiming, or reference edits.
Each window is a same-foot landing to same-foot landing with two flights.
The result is an open-loop diagnostic, not a gait/release pass or a teacher.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import groupby
import json
from pathlib import Path
import platform


GEOM_Z = .03  # Same foot-sphere flight threshold as the takeoff diagnostic.
SIDES = ("left", "right")
MIN_ACTIONS, MAX_ACTIONS = 12, 80
COEFFICIENTS, POPULATION, ELITES = 7, 16, 4
MAX_CYCLES, MAX_BUDGET = 3, 257
STANCE_BW, LANDING_BW = .50, .15
LANDING_FRAMES = 2
SCALES = dict(root_xyz=.10, root_angle=.35, joint=.25, root_linear_v=1.,
              root_angular_v=3., joint_v=5., slip=.25, stance_load=1.,
              flight_clearance=.03, flight_profile=.03, flight_load=1.,
              landing_load=1., landing_gap=.03, correction=1.)
WEIGHTS = dict(root_xyz=1., root_angle=.5, joint=1., root_linear_v=.3,
               root_angular_v=.2, joint_v=.25, slip=1., stance_load=3.,
               flight_clearance=4., flight_profile=1., flight_load=2.,
               landing_load=4., landing_gap=1., correction=.05)
TRACKING = ("root_xyz", "root_angle", "joint", "root_linear_v", "root_angular_v", "joint_v")


@dataclass(frozen=True)
class Cycle:
    start: int
    end: int  # Inclusive terminal state; not an action.
    middle: int
    side: int
    flights: tuple[tuple[int, int], tuple[int, int]]  # Absolute, half-open.

    @property
    def actions(self):
        return self.end - self.start

    @property
    def landings(self):
        return ((self.start, self.side), (self.middle, 1-self.side), (self.end, self.side))


def complete_cycles(sole):
    """Select consecutive alternating *reference* landings; never inspect the rollout.

    A flight has both soles above 3 cm and at least two native samples. A
    landing is the first frame no longer above that criterion; lower sole assigns side
    (a tie is ambiguous). Do not bridge short, censored or nonalternating events.
    """
    runs = []
    start = 0
    for air, run in groupby(sole, key=lambda row: min(row) > GEOM_Z):
        end = start + sum(1 for _ in run)
        if air:
            runs.append((start, end))
        start = end

    def side_at(f):
        l, r = sole[f]
        return None if abs(l-r) <= 1e-6 else int(r < l)

    cycles = []
    for pre, first, second in zip(runs, runs[1:], runs[2:]):
        if any(a == 0 or b == len(sole) or b-a < 2 for a, b in (pre, first, second)):
            continue
        start, middle, end = pre[1], first[1], second[1]
        if (not MIN_ACTIONS <= end-start <= MAX_ACTIONS
                or first[0]-start < LANDING_FRAMES or second[0]-middle < LANDING_FRAMES):
            continue
        x, y, z = map(side_at, (start, middle, end))
        if None not in (x, y, z) and x == z and x != y:
            cycles.append(Cycle(start, end, middle, x, (first, second)))
    return cycles


def spline_basis(actions):
    """Nonnegative partition of unity: clamped cubic B-spline, sampled by tick.

    Fix the first/last coefficients to zero to join frozen targets at the
    window boundaries. Bounded interior coefficients bound the whole curve.
    """
    import numpy as np

    degree = 3
    knots = np.r_[np.zeros(degree), np.linspace(0., 1., COEFFICIENTS-degree+1), np.ones(degree)]
    t = np.linspace(0., 1., actions)[:, None]
    b = ((t >= knots[:-1]) & (t < knots[1:])).astype(float)
    for p in range(1, degree+1):
        n = len(knots)-1-p
        left, right = knots[p:p+n]-knots[:n], knots[p+1:p+1+n]-knots[1:1+n]
        b = (np.divide(t-knots[:n], left, out=np.zeros((actions, n)), where=left > 0)*b[:, :n]
             + np.divide(knots[p+1:p+1+n]-t, right, out=np.zeros((actions, n)), where=right > 0)*b[:, 1:n+1])
    b[-1, -1] = 1.
    return b


def roll_cycle(plant, state, frozen, delta, substeps):
    """Same integration/PD path as Plant.roll, with source contact-point slip.

    The terminal contact probe is mj_forward with the last held target, not
    an additional step. Neither it nor the contact audit enters the dynamics.
    """
    import mujoco as mj
    import numpy as np
    from f1_d2_takeoff_shoot import two_sided

    m = plant.m
    d = mj.MjData(m)
    mj.mj_setState(m, d, state, plant.state_type)
    if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):
        raise ValueError("cycle seed has external force assistance")
    target = frozen.copy()
    target[:, plant.delta_idx] += delta
    sides = {int(g): s for s, row in enumerate(plant.feet) for g in row}
    jac, wrench = np.empty((3, m.nv)), np.empty(6)
    pose, vel, time, clearance, ankle, joint = [], [], [], [], [], []
    force, load, count, slip = [], [], [], []

    def sample():
        pose.append(d.qpos.copy())
        vel.append(d.qvel.copy())
        time.append(d.time)
        clearance.append(plant.clearance(d.qpos))
        ankle.append(plant.ankle(d.qpos)[1])
        joint.append(two_sided(d.qpos[plant.qa], plant.joint_range))

    def contacts(qvel):
        loads, counts, slip_energy = np.zeros(2), np.zeros(2, int), np.zeros(2)
        for i in range(d.ncon):
            c = d.contact[i]
            g = c.geom2 if c.geom1 == plant.ground else c.geom1 if c.geom2 == plant.ground else -1
            if g not in sides or c.efc_address < 0:
                continue
            s = sides[g]
            counts[s] += 1
            mj.mj_contactForce(m, d, i, wrench)
            normal = max(0., wrench[0])
            loads[s] += normal
            if normal > 0.:
                mj.mj_jac(m, d, jac, None, c.pos, int(m.geom_bodyid[g]))
                xy = jac[:2] @ qvel  # World-plane contact-point velocity, incl. rotation.
                slip_energy[s] += normal * (xy @ xy)
        return loads, counts, np.divide(slip_energy, loads, out=np.zeros(2), where=loads > 0.)

    sample()
    for k, u in enumerate(target):
        if k:
            mj.mj_forward(m, d)
        d.ctrl[plant.ca] = u
        for _ in range(substeps):
            qvel = d.qvel.copy()
            plant.step(d)
            # D2's implicitfast mj_step leaves contacts/Jacobian kinematics at the source.
            f, n, v2 = contacts(qvel)
            load.append(f)
            count.append(n)
            slip.append(v2)
            force.append(d.actuator_force[plant.ca].copy())
            sample()

    mj.mj_forward(m, d)
    terminal_load, terminal_count, _ = contacts(d.qvel)
    target_pose = np.tile(pose[0], (len(target), 1))
    target_pose[:, plant.qa] = target
    return {k: np.asarray(v) for k, v in dict(
        qpos=pose, qvel=vel, time_s=time, sole_m=clearance, ankle_margin_rad=ankle,
        joint_margin_rad=joint, target_rad=target, delta_rad=delta,
        target_ankle_margin_rad=[plant.ankle(q)[1] for q in target_pose],
        source_actuator_force=force, source_normal_load_n=load, source_ground_contacts=count,
        source_loaded_slip_sq_m2ps2=slip, terminal_normal_load_n=terminal_load,
        terminal_ground_contacts=terminal_count).items()}


def schedule(cycle, substeps):
    import numpy as np

    phase = np.full(cycle.actions, -1, int)  # -1 is flight, 0/1 are stance sides.
    for (landing, side), (takeoff, _) in zip(cycle.landings, cycle.flights):
        phase[landing-cycle.start:takeoff-cycle.start] = side
    return np.repeat(phase, substeps)


def objective(y, plant, cycle, refq, refv, refsole, phase, substeps, body_weight, bound):
    import numpy as np

    q, v = y["qpos"][::substeps], y["qvel"][::substeps]
    # Double-cover invariant root orientation distance.
    dot = abs(np.sum(q[:, 3:7]*refq[:, 3:7], axis=1))
    dot /= np.linalg.norm(q[:, 3:7], axis=1)*np.linalg.norm(refq[:, 3:7], axis=1)
    angle = 2*np.arccos(np.clip(dot, 0., 1.))

    def track(err):
        return .8*np.mean(err[1:]**2) + .2*np.mean(err[-1]**2)

    def ms(err):
        return np.mean(err**2)

    load = y["source_normal_load_n"] / body_weight
    air, stance = phase < 0, phase >= 0
    side = phase[stance]
    on, off = load[stance, side], load[stance, 1-side]
    under = lambda minimum, value: np.maximum(0., minimum-value)
    # Unloaded contacts cannot make the overall stance loss vanish: a distinct
    # support load deficit competes with no-slip, plus wrong-foot load.
    slip_sq = y["source_loaded_slip_sq_m2ps2"][stance, side]
    land_load, land_gap = [], []
    for f, s in cycle.landings:
        i = (f-cycle.start)*substeps
        if f == cycle.end:
            land_load.append(y["terminal_normal_load_n"][s] / body_weight)
            land_gap.append(y["sole_m"][-1, s])
        else:
            win = slice(i, i+LANDING_FRAMES*substeps)
            land_load.append(load[win, s].max())
            land_gap.append(y["sole_m"][win, s].min())
    # Score both soles, separately. Clearance floor at physics rate; reference
    # profile only on its native grid to avoid fabricating interpolated labels.
    air_ticks = air[::substeps]
    raw = dict(root_xyz=track(q[:, :3]-refq[:, :3]), root_angle=track(angle),
               joint=track(q[:, plant.qa]-refq[:, plant.qa]), root_linear_v=track(v[:, :3]-refv[:, :3]),
               root_angular_v=track(v[:, 3:6]-refv[:, 3:6]), joint_v=track(v[:, plant.va]-refv[:, plant.va]),
               slip=np.sum(on*slip_sq)/max(on.sum(), 1.),
               stance_load=ms(under(STANCE_BW, on))+ms(off),
               flight_clearance=ms(under(GEOM_Z, y["sole_m"][:-1][air])),
               flight_profile=ms(y["sole_m"][::substeps][:-1][air_ticks]-refsole[:-1][air_ticks]),
               flight_load=ms(load[air].sum(axis=1)),
               landing_load=ms(under(LANDING_BW, np.asarray(land_load))),
               landing_gap=ms(np.maximum(land_gap, 0.)), correction=ms(y["delta_rad"]/bound))
    raw = {k: float(v) for k, v in raw.items()}
    parts = {k: WEIGHTS[k]*v/SCALES[k]**2 for k, v in raw.items()}
    return dict(total=sum(parts.values()), tracking=sum(parts[k] for k in TRACKING),
                raw=raw, weighted=parts, landing_peak_or_terminal_load_bw=land_load,
                landing_min_or_terminal_gap_m=land_gap)


def cem(evaluate, shape, budget, bound, seed):
    """Diagonal Gaussian CEM with elite refit and a fixed rollout cap.

    Candidates violating any measured tendon margin (including the seed and
    terminal pose) cannot win. If needed, least-violating samples can shape the
    next proposal, but never appear as an optimized result.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    mean, sigma = np.zeros(shape), np.full(shape, .5*bound)
    trials, best = [], None

    def trial(params, generation):
        nonlocal best
        row = dict(trial=len(trials), generation=generation)
        trials.append(row)
        try:
            y, cost = evaluate(params)
        except RuntimeError as exc:
            if row["trial"] == 0:
                raise
            row.update(error=str(exc), admissible=False)
            return None, None
        margin = float(y["ankle_margin_rad"].min())
        total = cost["total"]
        if not np.isfinite([margin, total]).all():
            if row["trial"] == 0:
                raise ValueError("nonfinite baseline diagnostics")
            row.update(error="nonfinite diagnostics", admissible=False)
            return None, None
        ok = margin >= 0.
        row.update(total=total, measured_ankle_min_margin_rad=margin, admissible=ok)
        result = (row["trial"], params.copy(), y, cost)
        if ok and (best is None or total < best[3]["total"]):
            best = result
        return (not ok, max(0., -margin), total), result

    _, baseline = trial(mean, 0)
    generation = 0
    while len(trials) < budget:
        generation += 1
        batch = min(POPULATION, budget-len(trials))
        samples = np.clip(rng.normal(mean, sigma, size=(batch, *shape)), -bound, bound)
        ranked = []
        for params in samples:
            key, _ = trial(params, generation)
            if key is not None:
                ranked.append((key, params))
        if ranked:
            elite = np.stack([p for _, p in sorted(ranked, key=lambda item: item[0])[:ELITES]])
            mean = .25*mean + .75*elite.mean(axis=0)
            sigma = np.maximum(.08*bound, .25*sigma + .75*elite.std(axis=0))
    return baseline, best, trials


def optimize(x, ref, *, budget=65, bound=.15, seed=0, count=1, pin=None):
    if not (1 <= budget <= MAX_BUDGET and 0 < bound <= .35 and seed >= 0
            and 1 <= count <= MAX_CYCLES and (pin is None or count == 1)):
        raise ValueError("invalid budget, correction bound, seed or cycle selection")
    import mujoco as mj
    import numpy as np
    from f1_d2_takeoff_shoot import PARITY_QPOS, PARITY_QVEL, Plant, S, R, spans

    plant = Plant()
    refq, sole = plant.reference(ref)
    choices = complete_cycles(sole)
    selected = [c for c in choices if pin is None or c.start == pin][:count]
    if len(selected) != count:
        raise ValueError(f"not enough requested complete cycles; eligible starts: {[c.start for c in choices]}")
    refv = np.zeros((len(refq), plant.m.nv))
    refv[:, :3], refv[:, 3:6], refv[:, plant.va] = ref["root_v"], ref["root_w_local"], ref["qd"]
    bw = float(mj.mj_getTotalmass(plant.m)*np.linalg.norm(plant.m.opt.gravity))
    s = S.SUBSTEPS
    tol = np.array([PARITY_QPOS, PARITY_QVEL])

    def optimize_one(cycle):
        state, prefix = plant.recover(x, cycle.start)
        frozen = x["target"][cycle.start:cycle.end]
        win = slice(cycle.start, cycle.end+1)
        basis = spline_basis(cycle.actions)
        phase = schedule(cycle, s)
        parity = None

        def evaluate(params):
            nonlocal parity
            y = roll_cycle(plant, state, frozen, basis[:, 1:-1] @ params, s)
            if parity is None:  # The first evaluation is always zero-delta.
                parity = np.array([abs(y[k][::s]-x[k][win]).max() for k in ("qpos", "qvel")])
                if not np.all(parity <= tol):
                    raise ValueError(f"zero-delta replay diverged for cycle {cycle.start}: {parity.tolist()}")
            return y, objective(y, plant, cycle, refq[win], refv[win], sole[win], phase, s, bw, bound)

        baseline, best, trials = cem(evaluate, (COEFFICIENTS-2, len(plant.delta_idx)), budget, bound, seed)

        def audit(result):
            trial, params, y, cost = result
            air = y["sole_m"].min(axis=1) > GEOM_Z
            aligned = []
            for a, b in cycle.flights:
                w = slice((a-cycle.start)*s, (b-cycle.start)*s)
                aligned.append(dict(start=a, end_exclusive=b, both_clear_substeps=int(air[w].sum()),
                                    expected_substeps=len(air[w]), min_sole_m=float(y["sole_m"][w].min()),
                                    active_contact_substeps=int(y["source_ground_contacts"][w].any(axis=1).sum())))
            return dict(trial=trial, admissible=trials[trial]["admissible"], cost=cost,
                        coefficients_rad=np.pad(params, ((1, 1), (0, 0))).tolist(),
                        physical=dict(ankle_min_rad=float(y["ankle_margin_rad"].min()),
                                      target_ankle_min_rad=float(y["target_ankle_margin_rad"].min()),
                                      joint_min_rad=float(y["joint_margin_rad"].min()),
                                      flight_spans_relative_substeps=spans(air, 1), scheduled_flights=aligned),
                        series={k: v.tolist() for k, v in y.items()})

        return dict(window=asdict(cycle), horizon_actions=cycle.actions,
                    landings=[dict(frame=f, side=SIDES[i]) for f, i in cycle.landings],
                    parity=dict(prefix_max_abs_qpos_qvel=prefix.tolist(),
                                zero_delta_max_abs_qpos_qvel=parity.tolist(), tolerance_qpos_qvel=tol.tolist()),
                    reference=dict(qpos=refq[win].tolist(), qvel=refv[win].tolist(), sole_m=sole[win].tolist(),
                                   source_phase=phase.tolist()),
                    trials=trials, status=("no_ankle_admissible_rollout" if best is None else
                                           "baseline_retained" if best[0] == 0 else "improved_or_recovered"),
                    baseline=audit(baseline), optimized=None if best is None else audit(best))

    return dict(kind="D2_full_stride_cem_diagnostic_only", no_root_assist=True,
                eligible_cycles=[asdict(c) for c in choices], cycles=[optimize_one(c) for c in selected],
                search=dict(seed=seed, rollouts_per_cycle=budget, population=POPULATION, elite_count=ELITES,
                            cubic_spline_coefficients=COEFFICIENTS, correction_bound_rad=bound,
                            correction_joints=[plant.names[i] for i in plant.delta_idx]),
                objective=dict(scales=SCALES, weights=WEIGHTS, stance_min_body_weight=STANCE_BW,
                               landing_min_body_weight=LANDING_BW, landing_window_frames=LANDING_FRAMES),
                measurement=dict(control_dt_s=S.DT, physics_dt_s=plant.m.opt.timestep, substeps=s,
                                 clearance_threshold_m=GEOM_Z, body_weight_n=bw, sides=SIDES,
                                 source_phase_codes={"-1": "flight", "0": "left stance", "1": "right stance"},
                                 state_series_include_both_endpoints=True, source_series_exclude_terminal=True,
                                 terminal_contact_probe="mj_forward with last held target; no integration",
                                 ankle_veto="any negative measured tendon margin, including endpoints; targets audited only"),
                joints=plant.names, tendons=R.TENDONS, force_range_nm=plant.force_range.tolist(),
                environment=dict(mujoco=mj.__version__, numpy=np.__version__, python=platform.python_version()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("trace", "sim", "reference", "out"):
        p.add_argument("--"+k, required=True, type=Path)
    phase = p.add_mutually_exclusive_group()
    phase.add_argument("--cycles", type=int, default=1, choices=range(1, MAX_CYCLES+1),
                       help="optimize this many earliest complete cycles independently")
    phase.add_argument("--cycle-start", type=int, help="pin the initial reference landing frame")
    p.add_argument("--budget", type=int, default=65, help=f"rollouts per cycle including baseline (1–{MAX_BUDGET})")
    p.add_argument("--bound-rad", type=float, default=.15, help="absolute correction bound in (0, .35]")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if not (1 <= a.budget <= MAX_BUDGET and 0 < a.bound_rad <= .35 and a.seed >= 0):
        p.error("invalid budget, correction bound or seed")
    if a.out.exists() or a.out.resolve() in {a.trace.resolve(), a.sim.resolve(), a.reference.resolve()}:
        p.error("choose a new output path")
    try:
        from f1_d2_takeoff_shoot import load

        x, ref, hashes = load(a.trace, a.sim, a.reference)
        result = optimize(x, ref, budget=a.budget, bound=a.bound_rad, seed=a.seed, count=a.cycles, pin=a.cycle_start)
        result["sha256"] = hashes
        payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x") as f:
            f.write(payload+"\n")
    except (ImportError, OSError, KeyError, ValueError, RuntimeError) as exc:
        p.exit(1, f"cycle diagnostic: {exc}\n")
    print(json.dumps(dict(out=str(a.out), cycles=[dict(start=c["window"]["start"], status=c["status"],
          parity=c["parity"]["zero_delta_max_abs_qpos_qvel"], baseline=c["baseline"]["cost"]["total"],
          optimized=None if c["optimized"] is None else c["optimized"]["cost"]["total"]) for c in result["cycles"]])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
