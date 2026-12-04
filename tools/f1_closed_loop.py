#!/usr/bin/env python3
"""Closed loop on CPU MuJoCo: LocoGen (or mocap clip playback) -> 50 Hz reference stream -> external-goal ONNX of
the frozen tracker f1_all_e6b_s0 -> PD -> physics, no reset during the run.

Same physics, observation layout, frame alignment and fall criterion as tools/f1_sim2sim.py (which was checked
against PartyMimic's native replay). The robot is reset on reference frame 0 only (standing pose of the
generator); every later change of command / gait / clip is a live event of the reference stream.

    python tools/f1_closed_loop.py --policy eval/f1_all_e6b_s0/ckpt8k/stream/<tag>_<clip>.stream.onnx \
        --generator output/locogen_v1/locogen.onnx --timeline data/testsets/cmd_timelines/walk_speeds.json \
        --out eval/cmd/walk_speeds.npz --json eval/cmd/walk_speeds.json

Timeline: list of {"t": seconds, "cmd": [vx, vy, wz], "mode": "auto"|"walk"|"run"|"stand", "label": str},
                 {"t": ..., "play": "<clip stem>", "dir": "<motion dir>", "entry": 0, "hold": true},
                 {"t": ..., "release": true, "label": str}; plus "duration" (seconds) at the top level.
Metrics (json): per labelled segment the robot / reference velocity tracking error (yaw frame, 0.5 s smoothed,
transient 1.0 s excluded), per play / release event the switch time (max joint error < 0.15 rad for 0.2 s),
max joint error and tilt in the second after the switch, falls, generator and policy latency per frame.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import f1_cmd_stream as CS  # noqa: E402
import f1_locogen as LG  # noqa: E402
from f1_ref_stream import CONTROL_DT as DT  # noqa: E402
from f1_sim2sim import apply_mujoco_cfg, build_model, f1_tables, gains, mat_to_6d, quat_to_mat, yaw_mat  # noqa: E402
try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None

DECIMATION = 4


def smooth(x, win):
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        return smooth(x[:, None], win)[:, 0]
    if len(x) < 2:
        return x
    k = np.ones(win) / win
    pad = win // 2
    xp = np.concatenate((np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], win - 1 - pad, 0)))
    return np.stack([np.convolve(xp[:, i], k, mode="valid") for i in range(x.shape[1])], 1)[: len(x)]


def yaw_frame_vel(v_world, R):
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * v_world[:, 0] + s * v_world[:, 1], -s * v_world[:, 0] + c * v_world[:, 1], v_world[:, 2]), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="external-goal ONNX of the tracker")
    ap.add_argument("--generator", default=None, help="LocoGen ONNX (omit for a clip-only timeline)")
    ap.add_argument("--generator_mode", default="locogen", choices=("locogen", "cliploop", "hybrid"),
                    help="cliploop: time-scaled real-clip source; hybrid: ClipLoop for forward walk >= 1.0 m/s and run, LocoGen otherwise")
    ap.add_argument("--hybrid_walk_min", type=float, default=1.0)
    ap.add_argument("--cliploop_seen", default="data/motions/f1_walk,data/motions/f1_run_e1g", help="ClipLoop candidates limited to these (tracker training) libraries; 'none' = all")
    ap.add_argument("--cliploop_libs", default="walk=data/motions/f1_walk,data/motions/f1_walk_cmd run=data/motions/f1_run_e1g,data/motions/f1_run_cmd")
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--mjcf", default=str(REPO / "assets/f1/f1_party.xml"))
    ap.add_argument("--root_vel", default="centered", choices=("impose", "net", "centered"))
    ap.add_argument("--T_blend", type=float, default=0.6)
    ap.add_argument("--max_frames", type=int, default=0)
    args = ap.parse_args()
    tl = json.loads(Path(args.timeline).read_text())
    events = [dict(e, f=int(round(e["t"] / DT))) for e in tl["events"]]
    T = args.max_frames or int(round(tl["duration"] / DT))

    tables = f1_tables()
    names = list(tables["F1_JOINT_NAMES"])
    g = [gains(tables, n) for n in names]
    kp, kd, effort, armature = [x[0] for x in g], [x[1] for x in g], [x[2] for x in g], [x[3] for x in g]
    q0 = np.zeros(len(names))
    import re

    from f1_sim2sim import _default_joint_pos_dict, _tracked_bodies

    for k, v in _default_joint_pos_dict().items():
        for i, n in enumerate(names):
            if re.fullmatch(k, n):
                q0[i] = v
    alpha = np.array([0.25 * e / p for e, p in zip(effort, kp)])
    tracked = list(_tracked_bodies())
    sess = ort.InferenceSession(args.policy, providers=["CPUExecutionProvider"])
    meta = dict(sess.get_modelmeta().custom_metadata_map)
    assert meta["joint_names"].split(",") == names and meta.get("reference_interface") == "external_goal"
    H = int(meta["observation_history"])
    K = int(meta["goal_frames"])
    assert np.allclose([float(x) for x in meta["joint_stiffness"].split(",")], kp)
    assert np.allclose([float(x) for x in meta["action_scale"].split(",")], alpha)

    model = build_model(Path(args.mjcf), names, kp, kd, effort, armature)
    apply_mujoco_cfg(model)
    data = mujoco.MjData(model)
    jid = [model.joint(n).id for n in names]
    qadr = np.array([model.jnt_qposadr[j] for j in jid])
    dadr = np.array([model.jnt_dofadr[j] for j in jid])
    bid = [model.body(n).id for n in tracked]
    ctrl_adr = np.array([model.actuator(f"motor_{n}").id for n in names])
    obs_dim = len(names) * 2 + 3 + 3 + len(names) + 6

    import f1_cliploop_source as CL

    libs = dict(spec.split("=", 1) for spec in args.cliploop_libs.split())
    seen = None if args.cliploop_seen == "none" else ([d for d in args.cliploop_seen.split(",") if d] or None)
    if args.generator_mode == "cliploop":
        gen = CL.ClipLoopSource(libs, index_cache=str(REPO / "work/cliploop_index.json"), candidate_dirs=seen)
    elif args.generator_mode == "hybrid":
        gen = CL.HybridSource(CS.LocoGenSource(LG.LocoGenRuntime(args.generator), root_vel=args.root_vel),
                              CL.ClipLoopSource(libs, index_cache=str(REPO / "work/cliploop_index.json"), candidate_dirs=seen), walk_min=args.hybrid_walk_min)
    else:
        gen = CS.LocoGenSource(LG.LocoGenRuntime(args.generator), root_vel=args.root_vel) if args.generator else None
    mgr = CS.ReferenceManager(gen, K=K, T_blend=args.T_blend)
    mgr.add_events(events)

    def obs_of(prev_action, R_ref):
        R = quat_to_mat(data.qpos[3:7])
        return np.concatenate((data.qpos[qadr] - q0, data.qvel[dadr], data.qvel[3:6], -R[2, :], prev_action, mat_to_6d(R.T @ R_ref))).astype(np.float32)

    obs_hist = np.zeros((1, H, obs_dim), np.float32)
    t_gen = t_pol = 0.0
    mgr.ensure(0)
    rp, rq, jq = mgr.stream.frame(0)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = rp
    data.qpos[3:7] = rq / np.linalg.norm(rq)
    data.qpos[qadr] = jq
    R0 = quat_to_mat(rq)
    data.qvel[:] = 0
    data.ctrl[ctrl_adr] = jq
    mujoco.mj_forward(model, data)
    obs_hist[:] = obs_of(np.zeros(len(names)), R0)

    rec = {k: [] for k in ("q", "root_pos", "root_quat", "body_pos", "ref_p", "ref_q", "ref_rq", "ref_rp", "actions", "qvel", "tilt")}
    fell_at = None

    def fallen():
        R = quat_to_mat(data.qpos[3:7])
        return data.qpos[2] < 0.25 or np.arccos(np.clip(R[2, 2], -1.0, 1.0)) > 0.8

    def record(f):
        rp, rq, jq = mgr.stream.frame(f)
        rec["q"].append(data.qpos[qadr].copy())
        rec["root_pos"].append(data.qpos[0:3].copy())
        rec["root_quat"].append(data.qpos[3:7].copy())
        rec["body_pos"].append(data.xpos[bid].copy())
        rec["ref_p"].append(rp.copy())
        rec["ref_q"].append(jq.copy())
        rec["ref_rq"].append(rq.copy())
        rec["ref_rp"].append(rp.copy())
        rec["qvel"].append(data.qvel[:6].copy())
        R = quat_to_mat(data.qpos[3:7])
        rec["tilt"].append(float(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))

    f = 0
    record(0)
    if fallen():
        fell_at = 0
    a = np.zeros(len(names))
    t_loop0 = time.perf_counter()
    while fell_at is None and f < T - 1:
        t0 = time.perf_counter()
        mgr.ensure(f)
        t1 = time.perf_counter()
        goal = mgr.stream.goal(f)
        a = sess.run(None, {"obs_history": obs_hist, "goal": goal[None]})[0][0]
        t2 = time.perf_counter()
        t_gen += t1 - t0
        t_pol += t2 - t1
        data.ctrl[ctrl_adr] = q0 + alpha * a
        for _ in range(DECIMATION):
            mujoco.mj_step(model, data)
        rec["actions"].append(a.copy())
        f += 1
        record(f)
        if fallen():
            fell_at = f
            break
        obs_hist = np.concatenate((obs_hist[:, 1:], obs_of(a, quat_to_mat(mgr.stream.frame(f)[1]))[None, None]), 1)
    n = f + 1
    t_loop = time.perf_counter() - t_loop0
    out = {k: np.array(v) for k, v in rec.items()}
    info = mgr.frames_info[:n]
    clip_i = np.array([fr.get("clip_i", -1) for fr in info])
    clip_name = np.array([str(fr.get("clip", "")) for fr in info])
    clip_scale = np.array([float(fr.get("scale", 0.0) or 0.0) for fr in info])

    # ---- metrics ----
    R_robot = np.array([quat_to_mat(q) for q in out["root_quat"]])
    R_ref = np.array([quat_to_mat(q) for q in out["ref_rq"]])
    v_robot = yaw_frame_vel(out["qvel"][:, :3], R_robot)
    v_ref = yaw_frame_vel(np.array([mgr.stream.d["root_v"][i - mgr.stream.offset] for i in range(n)]), R_ref)
    w_robot, w_ref = out["qvel"][:, 5], np.array([mgr.stream.d["root_w"][i - mgr.stream.offset, 2] for i in range(n)])
    vs_robot = np.c_[smooth(v_robot[:, :2], 25), smooth(w_robot, 25)]
    vs_ref = np.c_[smooth(v_ref[:, :2], 25), smooth(w_ref, 25)]
    cmd = np.array([fr.get("cmd", [np.nan] * 3) for fr in info])
    cmd_t = np.array([fr.get("cmd_target", [np.nan] * 3) for fr in info])
    src = np.array([fr["src"] for fr in info])
    joint_err = np.abs(out["q"] - out["ref_q"]).max(1)
    joint_err_mean = np.abs(out["q"] - out["ref_q"]).mean(1)
    # A2-style local body error: tracked bodies of the reference by MuJoCo FK, robot and reference each in their
    # own pelvis heading frame
    from f1_sim2sim import fk_body_pos

    ref_body = fk_body_pos(Path(args.mjcf), names, tracked, out["ref_rp"], out["ref_rq"], out["ref_q"])
    local_err = np.zeros(n)
    for i in range(n):
        Hr, Hf = yaw_mat(R_robot[i]).T, yaw_mat(R_ref[i]).T
        pr = np.einsum("ij,bj->bi", Hr, out["body_pos"][i] - out["root_pos"][i])
        pf = np.einsum("ij,bj->bi", Hf, ref_body[i] - out["ref_rp"][i])
        local_err[i] = np.linalg.norm(pr - pf, axis=1).mean()
    res = {"timeline": args.timeline, "policy": Path(args.policy).name, "generator": Path(args.generator).name if args.generator else None, "generator_mode": args.generator_mode,
           "frames": int(n), "duration_s": float(n * DT), "success": fell_at is None, "fell_at": fell_at,
           "min_base_z": float(out["root_pos"][:, 2].min()), "max_tilt_rad": float(out["tilt"].max()),
           "joint_err_mean_rad": float(joint_err_mean.mean()), "joint_err_frame_max_mean_rad": float(joint_err.mean()),
           "latency_ms_per_frame": {"generator_stream": 1e3 * t_gen / max(n - 1, 1), "policy_onnx": 1e3 * t_pol / max(n - 1, 1),
                                    "loop_total": 1e3 * t_loop / max(n - 1, 1)},
           "events": mgr.log, "segments": [], "switches": []}
    # segments from label events (and from play / release boundaries)
    bounds = [(0, "start")] + [(e["f"], e.get("label") or e.get("event")) for e in mgr.log if e["event"] in ("label", "play", "release")] + [(n, "end")]
    for (fa, lab), (fb, _) in zip(bounds[:-1], bounds[1:]):
        if fb - fa < 10:
            continue
        kind = "clip" if (src[fa:fb] == "clip").mean() > 0.5 else "gen"
        a0 = min(fa + 50, fb - 1)  # 1.0 s transient
        seg = {"label": lab, "f": [fa, fb], "kind": kind, "duration_s": (fb - fa) * DT, "src_frac_gen": float((src[fa:fb] == "gen").mean())}
        # joint_err_rad: mean over frames and joints (the A3 definition of the baked-playback baseline);
        # frame_max: mean over frames of the per-joint maximum (stricter, reported only)
        seg.update({"joint_err_steady_rad": float(joint_err_mean[a0:fb].mean()), "local_body_err_steady_m": float(local_err[a0:fb].mean()),
                    "joint_err_frame_max_steady_rad": float(joint_err[a0:fb].mean()), "tilt_steady_rad": float(out["tilt"][a0:fb].max())})
        if kind == "gen":
            ct = cmd_t[a0:fb]
            ok = np.isfinite(ct).all(1)
            if ok.sum() > 5:
                err_r = vs_robot[a0:fb][ok] - ct[ok]
                err_f = vs_ref[a0:fb][ok] - ct[ok]
                # entry time: the robot's smoothed forward speed first reaches the command band (+/- max(0.2, 20 %)) and stays 0.5 s
                tgt = float(np.hypot(ct[ok][-1, 0], ct[ok][-1, 1])) * np.sign(ct[ok][-1, 0]) if np.hypot(ct[ok][-1, 0], ct[ok][-1, 1]) > 0.15 else 0.0
                tol = max(0.2, 0.2 * abs(tgt)) if abs(tgt) > 0.15 else 0.1
                vsx = vs_robot[fa:fb, 0]
                entry = None
                for i in range(len(vsx)):
                    if (np.abs(vsx[i:] - tgt) <= tol).all() and len(vsx) - i >= 25:
                        entry = round((fa + i - fa) * DT, 2)
                        break
                seg["entry_time_s"] = entry
                seg.update({"cmd_mean": ct[ok].mean(0).round(3).tolist(),
                            "robot_err_mean": np.abs(err_r).mean(0).round(4).tolist(), "robot_err_rms": np.sqrt((err_r ** 2).mean(0)).round(4).tolist(),
                            "robot_vel_mean": vs_robot[a0:fb][ok].mean(0).round(3).tolist(),
                            "ref_err_mean": np.abs(err_f).mean(0).round(4).tolist(),
                            "modes": sorted(set(info[i].get("mode", "") for i in range(fa, fb)))})
        seg["clips"] = sorted(set(clip_name[fa:fb]) - {""})
        if (clip_scale[fa:fb] > 0).any():
            seg["scale_mean"] = round(float(clip_scale[fa:fb][clip_scale[fa:fb] > 0].mean()), 3)
        seg.update({"joint_err_mean_rad": float(joint_err_mean[fa:fb].mean()), "joint_err_frame_max_mean_rad": float(joint_err[fa:fb].mean()),
                    "joint_err_p95_rad": float(np.percentile(joint_err[fa:fb], 95)),
                    "local_body_err_mean_m": float(local_err[fa:fb].mean()), "max_tilt_rad": float(out["tilt"][fa:fb].max())})
        res["segments"].append(seg)
    # switch time: the per-frame MEAN joint error (over the 29 joints) falls back to the pre-switch level + 0.05 rad
    # for >= 0.2 s (the tracker's steady error is reference dependent: dance ~0.03, generated walk ~0.1 rad)
    for e in mgr.log:
        if e["event"] in ("play", "release"):
            fa = e["f"]
            fb = min(fa + 50, n)
            pre = float(joint_err_mean[max(fa - 50, 0):fa].mean())
            e_m = joint_err_mean[fa:fb]
            settle = None
            for i in range(len(e_m)):
                if (e_m[i:] < pre + 0.05).all() and len(e_m) - i >= 10:
                    settle = round(i * DT, 2)
                    break
            res["switches"].append({"f": fa, "t": fa * DT, "event": e["event"], "clip": e.get("clip"), "entry": e.get("entry"),
                                    "entry_pose_dist_rad": e.get("entry_pose_dist_rad"), "pre_mean_joint_err_rad": round(pre, 4),
                                    "joint_err_max_rad": float(joint_err[fa:fb].max()), "mean_joint_err_max_rad": float(e_m.max()),
                                    "settle_time_s": settle, "max_tilt_rad": float(out["tilt"][fa:fb].max()),
                                    "fell": fell_at is not None and fa <= fell_at <= fb})
    res["final_frames_ok"] = fell_at is None or fell_at >= n - 1
    print(json.dumps({k: v for k, v in res.items() if k not in ("segments", "switches", "events")}, indent=1))
    for s_ in res["segments"]:
        print("SEG", json.dumps(s_))
    for s_ in res["switches"]:
        print("SW ", json.dumps(s_))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out, frames=np.arange(n), joint_names=np.array(names), body_names=np.array(tracked), src=src, cmd=cmd, cmd_target=cmd_t,
             v_robot=vs_robot, v_ref=vs_ref, joint_err=joint_err, joint_err_mean=joint_err_mean, local_body_err=local_err,
             clip_i=clip_i, clip_name=clip_name, clip_scale=clip_scale)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
