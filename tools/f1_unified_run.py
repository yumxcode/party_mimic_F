#!/usr/bin/env python3
"""Replay a fixed NPZ reference in CPU MuJoCo using one D2 external-goal policy."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import f1_unified_parity as P
import f1_unified_stack as S

SIDES = ("left", "right")
TENDONS = tuple(f"{side}_ankle_{op}" for side in SIDES for op in ("sum", "diff"))


def build_model():
    from work.d2.tools import f1_sim2sim as sim

    if S.sha256(S.XML) != S.XML_SHA:
        raise ValueError("D2 hard-ankle XML digest mismatch")
    names, _, pd, _, _ = S.tables()
    # The legacy constructor writes a sibling temporary XML. Keep the D2 stack read-only.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / S.XML.name
        shutil.copyfile(S.XML, path)
        model = sim.build_model(path, names, *pd)
    sim.apply_mujoco_cfg(model)
    if model.ntendon != 4 or not np.isclose(model.opt.timestep, S.DT / S.SUBSTEPS):
        raise ValueError("missing D2 tendons or wrong decimation")
    return model


def ankle_monitor(model):
    import mujoco as mj

    jadr, coef, limits = [], [], []
    for name in TENDONS:
        side, _, op = name.split("_")
        tid = model.tendon(name).id
        start, num = model.tendon_adr[tid], model.tendon_num[tid]
        wraps = slice(start, start + num)
        joints = [model.joint(f"{side}_ankle_{axis}_joint").id for axis in ("pitch", "roll")]
        c, limit = model.wrap_prm[wraps], model.tendon_range[tid]
        if (num != 2 or not model.tendon_limited[tid]
                or not np.all(model.wrap_type[wraps] == mj.mjtWrap.mjWRAP_JOINT)
                or not np.array_equal(model.wrap_objid[wraps], joints)
                or not np.allclose(c, [1, .68 if op == "sum" else -.68])
                or not np.allclose(limit, [-.55, .59])):
            raise ValueError(f"non-D2 ankle constraint: {name}")
        jadr.append(model.jnt_qposadr[joints]); coef.append(c); limits.append(limit)
    lo, hi = np.asarray(limits).T

    def sample(qpos):
        # mj_step's ten_length still belongs to the pre-integration state.
        value = np.sum(qpos[jadr] * coef, axis=1)
        return value, np.minimum(value - lo, hi - value)

    return sample


def legacy_action(sess, obs, quat_history, d, frame):
    idx = np.minimum(frame + np.arange(S.K + 2), len(d["q"]) - 1)
    feed = dict(proprio=obs[0, :, :-6].flatten(), root_quat_hist=quat_history.flatten(),
                ref_joint_pos=d["q"][idx].flatten(),
                ref_root=np.c_[d["root_p"][idx], d["root_quat"][idx]].flatten())
    return sess.run(["action"], feed)[0][None]


def replay(d, deploy, rows, subs, report, *, history_length=S.H, train=None, legacy=None,
           tilt_deg=(0., 0.), gyro_bias=(0., 0., 0.), frame_source=None, frames_total=None,
           ground_height_phase=False):
    """Fixed replay, or consume one LiveTick from frame_source(f) per control tick.

    Live replay requires d=None and an explicit positive frames_total. The
    first source call initializes physics; subsequent calls never reset it.
    The last tick evaluates the actor but does not apply its action, as offline.
    """
    if ground_height_phase and (frame_source is not None or legacy is not None or history_length != S.H):
        raise ValueError("ground-height phase requires fixed H10 replay without legacy audit")

    import mujoco as mj

    if frame_source is not None:
        if d is not None or legacy is not None or type(frames_total) is not int or frames_total < 1:
            raise ValueError("live replay requires d=None, positive frames_total and no legacy actor")
    elif frames_total is not None:
        raise ValueError("frames_total is only for live replay")
    else:
        frames_total = len(d["q"])
    history_length = S.history_length(history_length)
    if legacy is not None:
        if history_length != S.H:
            raise ValueError("legacy ABI audit is only supported for H=10")
        if any(tilt_deg) or any(gyro_bias):
            raise ValueError("legacy ABI audit is only supported at nominal sensing")
    report["observation_history"] = history_length
    model = build_model()
    names, tracked, _, q0, scale = S.tables()
    ids = [model.joint(n).id for n in names]
    qa, va = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    ca = [model.actuator(f"motor_{n}").id for n in names]
    bodies = [model.body(n).id for n in tracked]
    feet = [model.body(f"{side}_ankle_roll").id for side in SIDES]
    foot_geom = {i: feet.index(b) for i, b in enumerate(model.geom_bodyid) if b in feet}
    ground = model.geom("terrain").id
    sample_margin = ankle_monitor(model)
    data, fk = mj.MjData(model), mj.MjData(model)
    S.finite("sensing settings", tilt_deg, gyro_bias)
    mount = S.tilt_matrix(*np.deg2rad(tilt_deg))
    bias = np.asarray(gyro_bias)
    def initialize(p, quat, q, v, w, qd):
        data.qpos[:3], data.qpos[3:7], data.qpos[qa] = p, quat, q
        data.qvel[:3], data.qvel[3:6], data.qvel[va] = v, w, qd
        data.ctrl[ca] = q

    if frame_source is None:
        initialize(*(d[k][0] for k in ("root_p", "root_quat", "q", "root_v", "root_w_local", "qd")))
    bad_warning = int(mj.mjtWarning.mjWARN_BADQPOS)

    def check_state(step):
        S.finite("MuJoCo state", data.qpos, data.qvel, data.qacc)
        if not np.isclose(data.time, step * model.opt.timestep, rtol=0, atol=1e-8):
            raise RuntimeError(f"MuJoCo clock discontinuity at physics step {step}: {data.time}")
        if np.any(data.warning.number[bad_warning:]):
            raise RuntimeError(f"MuJoCo bad-state warning at physics step {step}")

    def fall(R, frame):
        tilt = float(np.arccos(np.clip(R[2, 2], -1, 1)))
        if report["fell_at"] is None and (data.qpos[2] <= .25 or tilt >= .8):
            report.update(fell_at=frame, fell_at_s=float(data.time))
        return tilt

    previous = np.zeros(S.J, dtype=np.float32)
    history = np.zeros((1, history_length, S.O), dtype=np.float32)
    quat_history = np.zeros((S.H, 8), dtype=np.float32) if legacy is not None else None
    for f in range(frames_total):
        report.update(attempted_frame=f, stage="frame")
        if frame_source is not None:
            report["stage"] = "reference_tick"
            tick = frame_source(f)
            if tick.f != f:
                raise ValueError(f"expected live reference tick {f}, got {tick.f}")
            p, quat, Rr, q, goal = tick.root_p, tick.root_quat, tick.root_R, tick.q, tick.goal
            arrays = (p, quat, Rr, q, goal, tick.root_v, tick.root_w_local, tick.qd)
            if tuple(a.shape for a in arrays) != ((3,), (4,), (3, 3), (S.J,), (S.G,), (3,), (3,), (S.J,)):
                raise ValueError("live tick does not match D2 reference ABI")
            S.finite("live reference tick", *arrays)
            if f == 0:
                initialize(p, quat, q, tick.root_v, tick.root_w_local, tick.qd)
            report["stage"] = "frame"
        else:
            p, quat, Rr, q = (d[k][f] for k in ("root_p", "root_quat", "root_R", "q"))
        mj.mj_forward(model, data)
        check_state(f * S.SUBSTEPS)
        R = S.ref.quat_to_mat(data.qpos[3:7])
        tilt = fall(R, f)
        o = S.observation(data.qpos[qa], data.qvel[va], data.qvel[3:6], R, Rr, previous, q0, mount, bias)
        g = (S.goal_at(d, f) if frame_source is None else goal)[None]
        if f == 0:
            history[:] = o
            if quat_history is not None:
                quat_history[:] = np.r_[data.qpos[3:7], quat]
        else:
            history[:, :-1] = history[:, 1:].copy()
            history[:, -1] = o
            if quat_history is not None:
                quat_history[:-1] = quat_history[1:].copy()
                quat_history[-1] = np.r_[data.qpos[3:7], quat]
        S.finite("actor inputs", history, g)
        fk.qpos[:3], fk.qpos[3:7], fk.qpos[qa] = p, quat, q
        mj.mj_kinematics(model, fk)
        load = np.zeros(2)
        wrench = np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            other = c.geom2 if c.geom1 == ground else c.geom1 if c.geom2 == ground else -1
            if other in foot_geom:
                mj.mj_contactForce(model, data, i, wrench)
                load[foot_geom[other]] += wrench[0]
        value, margin = sample_margin(data.qpos)
        row = dict(frames=f, time=data.time, q=data.qpos[qa].copy(), qd=data.qvel[va].copy(),
                   qpos=data.qpos.copy(), qvel=data.qvel.copy(), root_pos=data.qpos[:3].copy(),
                   root_quat=data.qpos[3:7].copy(), body_pos=data.xpos[bodies],
                   body_R=data.xmat[bodies].reshape(-1, 3, 3), ref_p=fk.xpos[bodies],
                   ref_q=q, ref_root_pos=p, ref_root_quat=quat,
                   foot=data.xpos[feet], foot_R=data.xmat[feet].reshape(2, 3, 3),
                   ref_foot=fk.xpos[feet], ref_foot_R=fk.xmat[feet].reshape(2, 3, 3),
                   force_l=load[0], force_r=load[1], tilt=tilt, ankle_value=value, ankle_margin=margin,
                   obs_history=history[0].copy(), goal=g[0])
        report["stage"] = "inference"
        extra = ()
        if ground_height_phase:
            ref_root_z = P.checked_ref_root_z(p[None, 2:3])
            row["ref_root_z"] = ref_root_z[0].copy()
            extra = (ref_root_z,)
        a = P.action(deploy(history, g, *extra), "ONNX action")
        row["actions"] = a
        row["target_q"] = raw = q0 + scale * a
        target = raw.copy()
        if report.get("project_ankle_target"):
            for side in SIDES:
                ip, ir = (names.index(f"{side}_ankle_{axis}_joint") for axis in ("pitch", "roll"))
                u, v = np.clip([raw[ip] + .68 * raw[ir], raw[ip] - .68 * raw[ir]], -.519, .559)
                target[ip], target[ir] = (u + v) / 2, (u - v) / 1.36
        row["applied_target_q"] = target
        for name, pose in (("reference", q), ("target", raw), ("applied_target", target)):
            candidate = data.qpos.copy()
            candidate[qa] = pose
            row[name + "_ankle_value"], row[name + "_ankle_margin"] = sample_margin(candidate)
        if train is not None:
            row["train_actions"] = P.action(train(history, g, *extra), "checkpoint action")
        if legacy is not None:
            row["legacy_actions"] = P.action(legacy_action(legacy, history, quat_history, d, f), "legacy action")
        rows.append(row)
        if f + 1 == frames_total:
            break  # final action is evaluated, never applied
        report["stage"] = "physics"
        data.ctrl[ca] = target
        for i in range(1, S.SUBSTEPS + 1):
            mj.mj_step(model, data)
            check_state(f * S.SUBSTEPS + i)
            value, margin = sample_margin(data.qpos)
            subs.append(dict(time=data.time, frame=f+1, step=i, ankle_value=value, ankle_margin=margin))
            fall(S.ref.quat_to_mat(data.qpos[3:7]), f + 1)
        previous = a


def outputs(path, rows, subs, report):
    report["frames_played"] = len(rows)
    if not rows:
        return
    x = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    n = len(rows)
    names, tracked, *_ = S.tables()
    for k in ("time", "frame", "step", "ankle_value", "ankle_margin"):
        x["sub_" + k] = np.array([r[k] for r in subs]) if subs else np.empty((0, 4) if k.startswith("ankle_") else (0,))
    x.update(joint_names=names, body_names=tracked, tendon_names=TENDONS, frames_total=report["frames_total"], fps=50)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **x)
    np.savez_compressed(path.with_name(path.stem + "_motion.npz"), fps=50, joint_pos=x["q"], joint_names=names,
                        body_names=tracked[:1], body_pos_w=x["root_pos"][:, None], body_quat_w=x["root_quat"][:, None])
    R, Rr = S.ref.quat_to_mat(x["root_quat"]), S.ref.quat_to_mat(x["ref_root_quat"])
    world = x["body_pos"] - x["ref_p"]
    local = ((x["body_pos"] - x["root_pos"][:, None]) @ S.ref.yaw_mat(R)
             - (x["ref_p"] - x["ref_root_pos"][:, None]) @ S.ref.yaw_mat(Rr))
    sub = x["sub_ankle_margin"]
    ankle_control = {}
    for kind, arr in (("measured", x["ankle_margin"]), ("reference", x["reference_ankle_margin"]),
                      ("raw_pd_target", x["target_ankle_margin"][:-1]),
                      ("applied_pd_target", x["applied_target_ankle_margin"][:-1])):
        ankle_control[kind] = dict(frames=len(arr), min_margin_rad=float(arr.min()) if arr.size else None,
                                  violating_frames=int((arr < 0).any(axis=1).sum()))
    report.update(joint_err_rad=float(abs(x["q"] - x["ref_q"]).mean()),
                  body_err_m=float(np.linalg.norm(world, axis=-1).mean()),
                  body_err_local_m=float(np.linalg.norm(local, axis=-1).mean()),
                  root_err_m=float(np.linalg.norm(x["root_pos"] - x["ref_root_pos"], axis=-1).mean()),
                  min_base_z=float(x["root_pos"][:, 2].min()), max_tilt_rad=float(x["tilt"].max()),
                  complete=n == report["frames_total"] and len(sub) == (n - 1) * S.SUBSTEPS,
                  ankle=dict(tendons=TENDONS, control=ankle_control, substeps=len(sub), min_margin_rad=float(sub.min()) if sub.size else None,
                             min_margin_by_tendon_rad=sub.min(axis=0).tolist() if sub.size else None,
                             violating_substeps=int((sub < 0).any(axis=1).sum()),
                             initial_min_margin_rad=float(x["ankle_margin"][0].min())))
    if "train_actions" in x:
        report["parity"] = P.compare(x["actions"], x["train_actions"])
    if "legacy_actions" in x:
        audit = P.compare(x["actions"], x["legacy_actions"])
        # Where old central differences have one extra real lookahead sample the two goals agree.
        audit["interior"] = P.compare(x["actions"][:n-S.K-1], x["legacy_actions"][:n-S.K-1]) if n > S.K+1 else None
        report["legacy_audit"] = audit


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-npz", "--ref_npz", type=Path, required=True)
    for name in ("onnx", "out", "json"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--ckpt", type=Path, help="trusted training checkpoint; check every action on identical inputs")
    p.add_argument("--legacy-onnx", type=Path, help="optional H=10 nominal diagnostic against the D2 four-input ABI")
    p.add_argument(S.GROUND_FLAG, action="store_true", help="opt into the native-50-Hz fixed H10 experimental graph")
    p.add_argument("--project-ankle-target", action="store_true", help="diagnostic PD-target projection; actor history stays raw")
    p.add_argument("--tilt-deg", nargs=2, metavar=("ROLL", "PITCH"), type=float, default=(0., 0.))
    p.add_argument("--gyro-bias", nargs=3, metavar=("X", "Y", "Z"), type=float, default=(0., 0., 0.))
    args = p.parse_args(argv)
    if args.ground_height_phase and (args.legacy_onnx or args.project_ankle_target):
        p.error(f"{S.GROUND_FLAG} requires unprojected replay without legacy audit")
    if args.out.suffix != ".npz" or args.json.suffix != ".json":
        p.error("expected --out *.npz and --json *.json")
    generated = (args.out, args.out.with_name(args.out.stem + "_motion.npz"), args.json)
    input_paths = {x.resolve() for x in (args.ref_npz, args.onnx, args.ckpt, args.legacy_onnx, S.XML) if x}
    if len({x.resolve() for x in generated}) != len(generated) or any(x.resolve() in input_paths for x in generated):
        p.error("output paths overlap each other or inputs")
    report = dict(success=False, complete=False, fell_at=None, fell_at_s=None, frames_played=0,
                  frames_total=None, parity=None, attempted_frame=None, stage="setup")
    report["project_ankle_target"] = args.project_ankle_target
    rows, subs = [], []
    try:
        d, info = S.load_reference(args.ref_npz, native_only=args.ground_height_phase)
        report.update(info)
        sess = P.session(args.onnx, ground_height_phase=args.ground_height_phase)
        history = P.history_length(sess)
        phase_kwargs = dict(ground_height_phase=True, session=sess) if args.ground_height_phase else {}
        train = P.torch_policy(args.ckpt, expected_history=history, **phase_kwargs) if args.ckpt else None
        if args.ground_height_phase:
            report[S.PHASE_ARG] = S.GROUND_PHASE
        legacy = P.session(args.legacy_onnx, legacy=True) if args.legacy_onnx else None
        report["sha256"] = {name: S.sha256(path) for name, path in
                            (("onnx", args.onnx), ("reference", args.ref_npz), ("ckpt", args.ckpt),
                             ("legacy_onnx", args.legacy_onnx), ("xml", S.XML)) if path is not None}
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            replay(d, P.onnx_policy(sess, ground_height_phase=args.ground_height_phase), rows, subs, report,
                   train=train, legacy=legacy,
                   history_length=history, tilt_deg=args.tilt_deg, gyro_bias=args.gyro_bias,
                   ground_height_phase=args.ground_height_phase)
        report["stage"] = "done"
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc), stage=report["stage"],
                               frame=report["attempted_frame"])
    try:
        outputs(args.out, rows, subs, report)
    except Exception as exc:
        report["output_error"] = dict(type=type(exc).__name__, message=str(exc))
    parity_pass = not args.ckpt or bool((report["parity"] or {}).get("passed"))
    report["success"] = (report["complete"] and report["fell_at"] is None and parity_pass
                         and "error" not in report and "output_error" not in report)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(text + "\n")
    print(text)
    # A complete fall is a scored rollout (legacy convention), not a runner failure.
    return int(not report["complete"] or not parity_pass or "error" in report or "output_error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
