#!/usr/bin/env python3
"""Build the F1 walk / run PartyMimic libraries from the recipe-processed UMR clips.

Per clip (work/umr_pm_rec/<recipe>/<group>/<clip>.npz):
  1. category  : walk | run | exclude (by source group / name; sways, pivots-in-place, martial arts,
                 getting-up, kick, dance are excluded; recovery pushes excluded)
  2. speed cap  : run clips must satisfy v_mean <= 2.4 and v_p95 <= 2.7 m/s (F1 envelope: >=3.0 infeasible)
  3. nine gates : tools/check_motion_f1.py definitions, thresholds unchanged, evaluated with
                 tools/f1_gate_windows.gate_window on the per-frame metrics of the npz.
                 Walk/run口径 (docs/walk_run_gates.md):
                   - gate 9, running (double-support frames < 10): the ankle-gap/hip-width ratio is
                     undefined (flight + single support); only the hip-roll adduction criterion applies.
                   - gate 8, wrist anti-pinning: waived when the *source* (unprocessed UMR npz) already pins
                     that wrist at its limit in >= 90 % of frames (UMR maps the human wrist to the F1 2-DoF
                     wrist and saturates it); the saturation criterion still applies.
  4. selection : whole clip if it passes; otherwise sliding windows (4 s, stride 1 s, >= 2.5 s) that pass,
                 greedy non-overlapping, longest first.
Writes data/motions/f1_walk, data/motions/f1_run (+ manifest.json) and data/testsets/f1_walk_holdout,
data/testsets/f1_run_holdout for the --holdout names.

Usage:
  python tools/f1_build_walk_run_library.py --recipe_dir work/umr_pm_rec/w9 --out_root data/motions
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
CLI_ARGS = {}
sys.path.insert(0, str(REPO / "tools"))
import check_motion_f1 as G  # noqa: E402
import f1_gate_windows as W  # noqa: E402

WALK_GROUPS = {"accad_walking", "accad_walking_extra", "cmu_locomotion", "hdm05_locomotion", "100style_locomotion", "cmu_walk"}
WALK_NAME_HINTS = ("side", "arc", "sidestep", "diagonal", "walk", "pause_restart")  # inside mixed groups
RUN_GROUPS = {"accad_running", "accad_male2_running", "accad_female1_running", "cmu_run"}
RUN_NAME_HINTS = ("run", "jog", "sprint")
EXCLUDE_HINTS = ("sway", "pivot", "martial", "stand_weichai", "getting_up", "kick", "dance", "recovery", "A1_", "A2_")
# UMR e4ea1c0 additions (cmd-generator library): CMU / HDM05 full walking trials, CMU slow walking; LAFAN1 run
# windows and ACCAD run turns / direction changes
EXTRA_WALK_GROUPS: set[str] = set()
EXTRA_RUN_GROUPS: set[str] = set()


def categorize(rel: str) -> str:
    group = rel.split("/")[0]
    name = Path(rel).stem.lower()
    is_run = any(h in name for h in RUN_NAME_HINTS) or group in RUN_GROUPS or group in EXTRA_RUN_GROUPS   # run / jog / sprint
    if not is_run and any(h in name for h in EXCLUDE_HINTS):
        return "exclude"
    if is_run:
        return "run"
    if group in WALK_GROUPS or group in EXTRA_WALK_GROUPS:
        return "walk"
    if any(h in name for h in WALK_NAME_HINTS):
        return "walk"
    return "exclude"


def per_frame_metrics_npz(npz: Path, model, data):
    d = np.load(npz)
    names = [str(x) for x in d["joint_names"]]
    jp = d["joint_pos"][:, [names.index(n) for n in G.F1_JOINT_NAMES]].astype(np.float64)
    rp = d["body_pos_w"][:, 0].astype(np.float64)
    rq_wxyz = d["body_quat_w"][:, 0].astype(np.float64)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    quat_xyzw = rq_wxyz[:, [1, 2, 3, 0]]
    T = len(jp)
    limits = G.urdf_limits()
    jid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in G.F1_JOINT_NAMES}
    qadr = np.array([model.jnt_qposadr[jid[n]] for n in G.F1_JOINT_NAMES])
    jlo = np.array([limits[n][0] for n in G.F1_JOINT_NAMES])
    jup = np.array([limits[n][1] for n in G.F1_JOINT_NAMES])
    bid = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, G.B(f"{s}_ankle_roll_link")) for s in ("left", "right")}
    hip_id = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_hip_yaw") for s in ("left", "right")}
    geom_names = {n: f"cap_{n}" for n in G.CAPSULE_R}
    geom_names.update({f"torso_{i}": f"torso_{i}" for i in range(len(G.TORSO_OFFSETS))})
    gid = {}
    for a, b in G.CHECK_PAIRS:
        for k in (a, b):
            if k not in gid:
                gid[k] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_names[k])
    sole_z = {s: np.full((T, 4), np.nan) for s in ("left", "right")}
    hip_pos = {s: np.full((T, 3), np.nan) for s in ("left", "right")}
    ank_pos = {s: np.full((T, 3), np.nan) for s in ("left", "right")}
    self_min = np.full(T, np.inf)
    self_pair = [None] * T
    lim_bad = np.zeros(T, bool)
    q = np.zeros(model.nq)
    for f in range(T):
        mujoco.mj_resetData(model, data)
        q[:] = data.qpos
        q[0:3] = rp[f]
        qq = quat_xyzw[f] / np.linalg.norm(quat_xyzw[f])
        q[3:7] = [qq[3], qq[0], qq[1], qq[2]]
        q[qadr] = jp[f]
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        for side in ("left", "right"):
            Rm = data.xmat[bid[side]].reshape(3, 3)
            hip_pos[side][f] = data.xpos[hip_id[side]]
            ank_pos[side][f] = data.xpos[bid[side]]
            for k, s in enumerate(G.FOOT_CORNERS[side]):
                sole_z[side][f, k] = (data.xpos[bid[side]] + Rm @ np.array(s))[2]
        for a, b in G.CHECK_PAIRS:
            dd = mujoco.mj_geomDistance(model, data, gid[a], gid[b], 5.0, None)
            if dd < self_min[f]:
                self_min[f], self_pair[f] = dd, [a, b]
        lim_bad[f] = bool(((jp[f] < jlo - 1e-4) | (jp[f] > jup + 1e-4)).any())
    dt = 1.0 / fps
    dq = np.abs(np.diff(jp, axis=0)) / dt

    def _vmargin(n):
        return 2.0 if "wrist" in n else 1.5
    vlim = np.array([_vmargin(n) * limits[n][2] for n in G.F1_JOINT_NAMES])
    vel_bad = (dq > vlim).any(axis=1)
    return dict(root_pos=rp, quat_xyzw=quat_xyzw, joints=jp, sole_z=sole_z, hip_pos=hip_pos, ank_pos=ank_pos,
                self_min=self_min, self_pair=self_pair, lim_bad=lim_bad, vel_bad=vel_bad, dt=dt, limits=limits,
                jlo=jlo, jup=jup, fps=fps)


def source_wrist_pin(src_npz: Path) -> set:
    """wrists that the unprocessed UMR source already pins within 0.05 rad of a limit in >=90% of frames"""
    if not src_npz.exists():
        return set()
    d = np.load(src_npz, allow_pickle=True)
    names = [str(x) for x in d["robot_joint_names"]]
    q = np.asarray(d["qpos"])[:, 7:]
    lim = G.urdf_limits()
    out = set()
    for k, n in enumerate(names):
        if "wrist" not in n:
            continue
        lo, hi, _ = lim[n]
        sat = (q[:, k] <= lo + 0.05) | (q[:, k] >= hi - 0.05)
        if sat.mean() >= 0.9:
            out.add(n)
    return out


def evaluate(rep: dict, category: str, pinned: set) -> tuple[bool, list, list]:
    """walk/run口径 on top of the unchanged gate thresholds. Returns (pass, failed_gates, waivers)."""
    failed = [k for k in ("ground", "self", "limits", "vel", "height", "continuity", "flatness", "arm", "stance")
              if not rep[k]["pass"]]
    waivers = []
    if "stance" in failed and rep["stance"]["ds_frames"] < 10:
        # running / turning gaits: < 10 double-support frames -> the ankle-gap/hip-width ratio is not
        # measurable (the gate's own validity precondition); the hip-roll adduction criterion still applies
        j = rep["_joints"]
        li = G.F1_JOINT_NAMES.index("left_hip_roll_joint")
        ri = G.F1_JOINT_NAMES.index("right_hip_roll_joint")
        thr = np.radians(3.0)
        both = ((j[:, li] < -thr) & (j[:, ri] > thr)).mean() * 100
        if both <= 3.0:
            failed.remove("stance")
            waivers.append(f"stance:no_double_support(ds={rep['stance']['ds_frames']},adduct {both:.2f}%)")
    if "arm" in failed:
        rom = rep["arm"]["wrist_rom"]
        bad_rom = [n for n, v in rom.items() if v < 2.0]
        if rep["arm"]["any_sat_pct"] <= 10.0 and all(n in pinned for n in bad_rom):
            failed.remove("arm")
            waivers.append("arm:source_pinned_wrist(" + ",".join(bad_rom) + ")")
    return (len(failed) == 0), failed, waivers


def gate_args():
    ap = argparse.ArgumentParser()
    for k, v in [("penetration_tol", 0.015), ("self_clearance", 0.005), ("vel_margin", 1.5), ("contact_h", 0.03),
                 ("stance_min_frames", 5), ("pitch_lim", 10.0), ("roll_lim", 8.0), ("flat_min_pct", 90.0), ("gate7_mode", "stance"),
                 ("arm_sat_margin", 0.05), ("arm_sat_max_pct", 10.0), ("arm_dead_rom_pct", 2.0),
                 ("stance_gap_min", 1.15), ("stance_gap_p5_min", 0.70), ("adduct_deg", 3.0), ("adduct_max_pct", 3.0),
                 ("loaded_head_frac", 0.15), ("loaded_tail_frac", 0.25)]:
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--height_range", type=float, nargs=2, default=(0.35, 1.0))
    ap.add_argument("--ignore_gates", default="")
    args = ap.parse_args([])
    for k in ("gate7_mode", "pitch_lim", "roll_lim", "flat_min_pct", "stance_min_frames", "loaded_head_frac", "loaded_tail_frac"):
        if k in CLI_ARGS:
            setattr(args, k, CLI_ARGS[k])
    return args


def write_clip(src_npz: Path, out: Path, a: int, b: int, j_mj_order):
    d = np.load(src_npz)
    np.savez(out, fps=d["fps"], joint_pos=d["joint_pos"][a:b], body_pos_w=d["body_pos_w"][a:b],
             body_quat_w=d["body_quat_w"][a:b], joint_names=d["joint_names"], source=str(d["source"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe_dir", type=Path, default=REPO / "work/umr_pm_rec/w9")
    ap.add_argument("--src_dir", type=Path, default=REPO / "work/umr_pm", help="unprocessed 50 Hz npz (wrist-pin evidence, speed)")
    ap.add_argument("--umr_src", type=Path, default=REPO / "data/umr_f1", help="raw UMR npz (wrist-pin evidence)")
    ap.add_argument("--out_root", type=Path, default=REPO / "data/motions")
    ap.add_argument("--test_root", type=Path, default=REPO / "data/testsets")
    ap.add_argument("--selfretarget_dir", type=Path, default=REPO / "work/UMR/umr_out/f1_selfretarget")
    ap.add_argument("--holdout", type=str, default="", help="comma list of clip names (recipe dir rel path, no ext) reserved for held-out")
    ap.add_argument("--win", type=int, default=200)
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--min_win", type=int, default=125)
    ap.add_argument("--v_mean_cap", type=float, default=2.4)
    ap.add_argument("--v_p95_cap", type=float, default=2.7)
    ap.add_argument("--gate7_mode", choices=("stance", "loaded"), default="stance", help="gate 7 flatness phase (plan rev v4: loaded with --pitch_lim 15 --roll_lim 10)")
    ap.add_argument("--pitch_lim", type=float, default=10.0)
    ap.add_argument("--roll_lim", type=float, default=8.0)
    ap.add_argument("--walk_groups", default="", help="comma list of extra source groups categorised as walk")
    ap.add_argument("--run_groups", default="", help="comma list of extra source groups categorised as run")
    ap.add_argument("--lib_suffix", default="", help="write f1_walk<suffix> / f1_run<suffix> (keeps the tracker's libraries intact)")
    ap.add_argument("--rejected_json", default=str(REPO / "work/walk_run_rejected.json"))
    args = ap.parse_args()
    global CLI_ARGS
    CLI_ARGS = {k: getattr(args, k) for k in ("gate7_mode", "pitch_lim", "roll_lim")}
    EXTRA_WALK_GROUPS.update(g for g in args.walk_groups.split(",") if g)
    EXTRA_RUN_GROUPS.update(g for g in args.run_groups.split(",") if g)

    model = W.build_model()
    data = mujoco.MjData(model)
    gargs = gate_args()
    holdout = {h.strip() for h in args.holdout.split(",") if h.strip()}
    libs = {"walk": [], "run": []}
    rejected = []
    files = sorted(args.recipe_dir.rglob("*.npz"))
    files = [f for f in files if "_gates" not in f.parts]
    for f in files:
        rel = str(f.relative_to(args.recipe_dir))
        cat = categorize(rel)
        if cat == "exclude":
            rejected.append({"clip": rel, "reason": "category"})
            continue
        m = per_frame_metrics_npz(f, model, data)
        T = len(m["joints"])
        fps = m["fps"]
        v = np.linalg.norm(np.diff(m["root_pos"][:, :2], axis=0), axis=1) * fps
        v_mean, v_p95 = float(v.mean()), float(np.percentile(v, 95))
        # source wrist pin evidence: raw UMR npz (release or self-retargeted) by stem
        stem = Path(rel).stem
        cands = list(args.umr_src.rglob(stem + ".npz")) + list(args.selfretarget_dir.rglob(stem + ".npz"))
        pinned = source_wrist_pin(cands[0]) if cands else set()
        origin = "UMR 现有数据" if any(args.umr_src.rglob(stem + ".npz")) else ("UMR 自行重定向" if cands else "unknown")
        if "cmu_" in stem or stem.startswith("M2_") or stem.startswith("F1_"):
            origin = "UMR 自行重定向"

        def ev(a, b):
            rep = W.gate_window(m, a, b, gargs)
            rep["_joints"] = m["joints"][a:b]
            ok, failed, waivers = evaluate(rep, cat, pinned)
            if cat == "run":
                vv = v[a:max(b - 1, a + 1)]
                vm, vp = float(vv.mean()), float(np.percentile(vv, 95))
                rep["_speed"] = (vm, vp)
                if vm > args.v_mean_cap or vp > args.v_p95_cap:
                    ok = False
                    failed = list(failed) + [f"speed v_mean {vm:.2f} p95 {vp:.2f}"]
            return ok, failed, waivers, rep

        ok, failed, waivers, rep = ev(0, T)
        segs = []
        if ok:
            segs.append((0, T, waivers))
        else:
            wins = []
            for a in range(0, max(T - args.min_win, 0) + 1, args.stride):
                b = min(a + args.win, T)
                if b - a < args.min_win:
                    continue
                okw, fw, ww, _ = ev(a, b)
                if okw:
                    wins.append((a, b, ww))
            wins.sort(key=lambda w: w[1] - w[0], reverse=True)
            used = np.zeros(T, bool)
            for a, b, ww in wins:
                if not used[a:b].any():
                    used[a:b] = True
                    segs.append((a, b, ww))
            segs.sort(key=lambda s: s[0])
        name = stem
        if name in holdout:
            dest_dir = args.test_root / f"f1_{cat}_holdout{args.lib_suffix}"
        else:
            dest_dir = args.out_root / f"f1_{cat}{args.lib_suffix}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        if not segs:
            rejected.append({"clip": rel, "reason": "gates:" + ",".join(failed), "v_mean": v_mean, "v_p95": v_p95})
            continue
        for k, (a, b, ww) in enumerate(segs):
            out_name = name if len(segs) == 1 else f"{name}_w{k}"
            write_clip(f, dest_dir / f"{out_name}.npz", a, b, None)
            rec = {"name": out_name, "category": cat, "origin": origin, "source_clip": rel,
                   "source_frames": [a, b], "frames": int(b - a), "duration_s": float((b - a) / fps),
                   "v_mean": float(v[a:max(b - 1, a + 1)].mean()), "v_p95": float(np.percentile(v[a:max(b - 1, a + 1)], 95)),
                   "whole_clip": len(segs) == 1 and a == 0 and b == T, "gates_full_clip_failed": failed, "waivers": ww,
                   "flat_pct": [rep["flatness"]["left"]["flat_pct"], rep["flatness"]["right"]["flat_pct"]],
                   "adduct_pct": rep["stance"]["adduct_pct"], "ds_ratio_mean": rep["stance"]["mean"],
                   "ground_min": rep["ground"]["min_z"], "self_min": rep["self"]["min_dist"], "heldout": name in holdout}
            if not rec["heldout"]:
                libs[cat].append(rec)
            print(f"[{cat}] {out_name} [{a},{b}) {rec['duration_s']:.1f}s v={rec['v_mean']:.2f} {'whole' if rec['whole_clip'] else 'window'} waivers={len(ww)}", flush=True)
    for cat, recs in libs.items():
        out_dir = args.out_root / f"f1_{cat}{args.lib_suffix}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.json").write_text(json.dumps(recs, indent=1, ensure_ascii=False))
        tot = sum(r["duration_s"] for r in recs)
        print(f"{cat}: {len(recs)} clips, {tot:.1f}s, v_mean range {min(r['v_mean'] for r in recs):.2f}-{max(r['v_mean'] for r in recs):.2f}" if recs else f"{cat}: 0")
    Path(args.rejected_json).write_text(json.dumps(rejected, indent=1, ensure_ascii=False))
    print(f"rejected {len(rejected)} -> {args.rejected_json}")


if __name__ == "__main__":
    main()
