#!/usr/bin/env python3
"""Gait metrics for walk/run acceptance on a 50 Hz motion (PartyMimic npz, reference or policy rollout).

Definitions (frozen in docs/acceptance_plan_walk_run.md before training; contact_h and the stance run
length are those of gate 7 in tools/check_motion_f1.py):
  sole        : the four sole corners of check_motion_f1.FOOT_CORNERS via FK on assets/f1/f1_party.xml
  contact     : lowest sole corner - 0.002 < contact_h (0.03 m)
  stance      : contact runs >= stance_min_frames (5 @ 50 Hz = 0.1 s)
  slip        : horizontal speed of the sole centre (mean of the 4 corners, 5-frame smoothed) on stance
                frames, m/s (p50 / p95; interior = excluding the first/last 2 frames of each run), and the
                net drift of the sole centre over the stance interior per run (slip_drift_*), and the mid-stance
                drift over 25-75 % of each run (slip_mid_drift_*: the acceptance gate W6/R6)
  swing apex  : per swing gap between stance runs (>= 3 frames), max of (lowest corner - 0.002); clip value = median
  cadence     : stance runs per second per foot (steps/s), averaged over both feet
  flight      : frames with both feet' lowest corner - 0.002 > contact_h, in runs >= 2 frames (40 ms);
                reported as % of frames
  speed       : mean horizontal root speed (world) and net displacement / duration
Usage:
  python tools/f1_gait_metrics.py --npz <motion>.npz --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import check_motion_f1 as G  # noqa: E402
import f1_gate_windows as W  # noqa: E402

_MODEL = None
_DATA = None


def model():
    global _MODEL, _DATA
    if _MODEL is None:
        _MODEL = W.build_model()
        _DATA = mujoco.MjData(_MODEL)
    return _MODEL, _DATA


def runs_of(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, i = [], 0
    T = len(mask)
    while i < T:
        if mask[i]:
            j = i
            while j < T and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def sole_corners(npz: Path, contact_h: float = 0.03, stride: int = 1):
    model_, data = model()
    d = np.load(npz)
    names = [str(x) for x in d["joint_names"]]
    jp = d["joint_pos"][:, [names.index(n) for n in G.F1_JOINT_NAMES]].astype(np.float64)
    rp = d["body_pos_w"][:, 0].astype(np.float64)
    rq = d["body_quat_w"][:, 0].astype(np.float64)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    T = len(jp)
    jid = {n: mujoco.mj_name2id(model_, mujoco.mjtObj.mjOBJ_JOINT, n) for n in G.F1_JOINT_NAMES}
    qadr = np.array([model_.jnt_qposadr[jid[n]] for n in G.F1_JOINT_NAMES])
    bid = {s: mujoco.mj_name2id(model_, mujoco.mjtObj.mjOBJ_BODY, G.B(f"{s}_ankle_roll_link")) for s in ("left", "right")}
    q = np.zeros(model_.nq)
    sole_min = {s: np.full(T, np.nan) for s in ("left", "right")}
    sole_c = {s: np.full((T, 3), np.nan) for s in ("left", "right")}
    sole_pitch = {s: np.full(T, np.nan) for s in ("left", "right")}  # heel-toe sole pitch (deg, + = heel up)
    for f in range(0, T, stride):
        mujoco.mj_resetData(model_, data)
        q[:] = data.qpos
        q[0:3] = rp[f]
        qq = rq[f] / np.linalg.norm(rq[f])
        q[3:7] = qq
        q[qadr] = jp[f]
        data.qpos[:] = q
        mujoco.mj_forward(model_, data)
        for s in ("left", "right"):
            Rm = data.xmat[bid[s]].reshape(3, 3)
            cs = np.array([data.xpos[bid[s]] + Rm @ np.array(c) for c in G.FOOT_CORNERS[s]])
            sole_min[s][f] = cs[:, 2].min() - G.FOOT_SPHERE_R
            sole_c[s][f] = cs.mean(0)
            sole_pitch[s][f] = np.degrees(np.arctan2(cs[[0, 2], 2].mean() - cs[[1, 3], 2].mean(), G.FOOT_LEN))
    return dict(sole_min=sole_min, sole_c=sole_c, sole_pitch=sole_pitch, root=rp, fps=fps, T=T, stride=stride)


def gait_metrics(npz: Path, contact_h: float = 0.03, stance_min_frames: int = 5, flight_min_frames: int = 2) -> dict:
    m = sole_corners(npz, contact_h)
    fps, T = m["fps"], m["T"]
    out = {"frames": T, "fps": fps, "feet": {}}
    all_slip, all_slip_int, apexes, steps, drifts, drifts_cm, mid_cm, exc = [], [], [], [], [], [], [], []
    contact = {}
    stance_any = np.zeros(T, bool)
    for s in ("left", "right"):
        c = m["sole_min"][s] < contact_h
        contact[s] = c
        st = runs_of(c, stance_min_frames)
        for a_, b_ in st:
            exc.append(float(np.nanmax(m["sole_pitch"][s][a_:b_]) - np.nanmin(m["sole_pitch"][s][a_:b_])))
        stance_any |= np.isin(np.arange(T), np.concatenate([np.arange(a, b) for a, b in st])) if st else stance_any
        sc_s = m["sole_c"][s]
        # jitter-robust frame speed: sole centre smoothed with a 5-frame moving average before differencing
        k = np.ones(5) / 5
        pad = 2
        scs = np.stack([np.convolve(np.concatenate([sc_s[:pad][::-1, i], sc_s[:, i], sc_s[-pad:][::-1, i]]), k, mode="same")[pad:pad + T]
                        for i in range(3)], 1)
        sl = np.linalg.norm(np.diff(scs, axis=0), axis=1) * fps
        for a, b in st:
            seg = sl[a:max(b - 1, a + 1)]
            if len(seg):
                all_slip.extend(seg.tolist())
                if len(seg) > 4:
                    all_slip_int.extend(seg[2:-2].tolist())
            if b - a > 4:
                # net drift of the sole centre over the stance interior (what "sliding" looks like)
                drift = np.linalg.norm(sc_s[b - 3, :2] - sc_s[a + 2, :2])
                drifts.append(float(drift / ((b - 3) - (a + 2)) * fps))
                drifts_cm.append(float(drift * 100))
            n_r = b - a
            i0, i1 = a + int(np.ceil(0.25 * n_r)), b - int(np.ceil(0.25 * n_r))
            if i1 - i0 >= 2:
                # mid-stance drift (25-75 % of the run): the loaded phase, where the foot must be planted
                mid_cm.append(float(np.linalg.norm(sc_s[i1, :2] - sc_s[i0, :2]) * 100))
        # swing apexes: gaps between consecutive stance runs (or clip start/end) of >= 3 frames
        bounds = [0] + [x for ab in st for x in ab] + [T]
        for i in range(0, len(bounds) - 1, 2):
            a, b = bounds[i], bounds[i + 1]
            if b - a >= 3:
                apexes.append(float(np.nanmax(m["sole_min"][s][a:b])))
        steps.append(len(st))
        out["feet"][s] = {"stance_runs": len(st), "stance_frames": int(sum(b - a for a, b in st)),
                          "contact_pct": float(c.mean() * 100)}
    dur = T / fps
    flight_mask = (m["sole_min"]["left"] > contact_h) & (m["sole_min"]["right"] > contact_h)
    fr = runs_of(flight_mask, flight_min_frames)
    flight_frames = sum(b - a for a, b in fr)
    v = np.linalg.norm(np.diff(m["root"][:, :2], axis=0), axis=1) * fps
    out.update({
        "slip_p50": float(np.percentile(all_slip, 50)) if all_slip else None,
        "slip_p95": float(np.percentile(all_slip, 95)) if all_slip else None,
        "slip_interior_p50": float(np.percentile(all_slip_int, 50)) if all_slip_int else None,
        "slip_interior_p95": float(np.percentile(all_slip_int, 95)) if all_slip_int else None,
        "stance_frames_total": len(all_slip),
        "slip_drift_rate_p50": float(np.percentile(drifts, 50)) if drifts else None,
        "slip_drift_rate_p95": float(np.percentile(drifts, 95)) if drifts else None,
        "slip_drift_cm_p50": float(np.percentile(drifts_cm, 50)) if drifts_cm else None,
        "slip_drift_cm_p95": float(np.percentile(drifts_cm, 95)) if drifts_cm else None,
        "stance_runs": len(drifts),
        "slip_mid_drift_cm_p50": float(np.percentile(mid_cm, 50)) if mid_cm else None,
        "slip_mid_drift_cm_p90": float(np.percentile(mid_cm, 90)) if mid_cm else None,
        "swing_apex_median_m": float(np.median(apexes)) if apexes else None,
        "swing_apex_p25_m": float(np.percentile(apexes, 25)) if apexes else None,
        "swing_apexes_m": [round(a, 4) for a in apexes],
        "roll_excursion_deg": float(np.median(exc)) if exc else None,
        "cadence_steps_per_s": float(np.mean(steps) / dur),
        "flight_pct": float(flight_frames / T * 100),
        "flight_runs": len(fr),
        "double_support_pct": float((contact["left"] & contact["right"]).mean() * 100),
        "speed_mean_mps": float(v.mean()) if len(v) else None,
        "speed_p95_mps": float(np.percentile(v, 95)) if len(v) else None,
        "net_disp_m": float(np.linalg.norm(m["root"][-1, :2] - m["root"][0, :2])),
        "duration_s": float(dur),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--contact_h", type=float, default=0.03)
    ap.add_argument("--stance_min_frames", type=int, default=5)
    args = ap.parse_args()
    g = gait_metrics(args.npz, args.contact_h, args.stance_min_frames)
    g.pop("swing_apexes_m", None)
    print(json.dumps(g, indent=1))
    if args.json:
        args.json.write_text(json.dumps(g, indent=1))


if __name__ == "__main__":
    main()
