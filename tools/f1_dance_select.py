#!/usr/bin/env python3
"""Rank the 49-clip F1 dance library (data/motions/f1) for the sim2real deployment clip.

The task asks for a clip that (a) has upper-body expression, (b) has footwork, and (c) is smooth.
This script computes per-clip metrics from the reference motion only (FK with the F1 MJCF, no
simulation) and ranks them with an explicit, fixed score.

Foot phases are defined on the reference sole corners (the same corners as
``tools/check_motion_f1.py`` gate 7, z = -0.0337 in the ankle-roll frame):
  * lifted  = the highest sole corner of a foot is above ``--lift_h`` (default 0.06 m): the foot is
              clearly off the ground;
  * single support = exactly one foot lifted, the other grounded (lowest corner < 0.03 m);
  * flight = both feet lifted; double support = both grounded.
A step is a rising edge of "lifted" (one swing episode per foot).

Metrics: duration, steps, single/flight/double fractions, joint jerk RMS (smoothness), peak joint
speed, upper-body joint speed energy (shoulder/elbow/wrist) and total range, lower-body range.

Selection (hard constraints, fixed before looking at the ranking): duration >= 3 s, steps >= 6,
single support >= 20 %, flight <= 5 %, upper speed energy >= 1.0 rad^2/s^2 and upper range >= 10 rad,
jerk RMS <= 600 rad/s^3, peak joint speed <= 12 rad/s. The score is
  -0.5* Jerk/median - 0.5* qd_max/median + 0.8* upper_E/median + 0.5* min(steps,12)/6
  + 0.3* min(single,0.4)/0.2
and the highest score is selected.

Usage:
  python tools/f1_dance_select.py --motion_dir data/motions/f1 --out work/dance_select.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
MJCF = REPO / "assets" / "f1" / "f1_party.xml"
UPPER = list(range(15, 29))   # shoulder / elbow / wrist
LOWER = list(range(0, 12))    # legs
FOOT_CORNERS = {
    "left": [(-0.0967, -0.0395, -0.0337), (0.1071, -0.0395, -0.0337),
             (-0.0967, 0.0365, -0.0337), (0.1071, 0.0365, -0.0337)],
    "right": [(-0.0967, -0.0365, -0.0337), (0.1071, -0.0365, -0.0337),
              (-0.0967, 0.0395, -0.0337), (0.1071, 0.0395, -0.0337)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion_dir", default="data/motions/f1")
    ap.add_argument("--out", default="work/dance_select.json")
    ap.add_argument("--lift_h", type=float, default=0.06)
    ap.add_argument("--ground_h", type=float, default=0.03)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(model)
    jnames = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    assert len(jnames) == 29, len(jnames)
    qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in jnames])
    body_ids = [model.body(n).id for n in ("left_ankle_roll", "right_ankle_roll")]

    rows = []
    for path in sorted(Path(args.motion_dir).glob("*.npz")):
        d = np.load(path)
        fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        q = d["joint_pos"].astype(float)
        T = len(q)
        dt = 1.0 / fps
        qd = np.gradient(q, dt, axis=0)
        jerk = np.gradient(np.gradient(qd, dt, axis=0), dt, axis=0)
        root = d["body_pos_w"][:, 0].astype(float)
        vxy = np.linalg.norm(np.gradient(root[:, :2], dt, axis=0), axis=-1)
        zmin = np.zeros((T, 2))
        zmax = np.zeros((T, 2))
        for f in range(T):
            mujoco.mj_resetData(model, data)
            data.qpos[0:3] = d["body_pos_w"][f, 0]
            data.qpos[3:7] = d["body_quat_w"][f, 0]
            data.qpos[qadr] = q[f]
            mujoco.mj_forward(model, data)
            for s, bid in enumerate(body_ids):
                R = data.xmat[bid].reshape(3, 3)
                zs = [(data.xpos[bid] + R @ np.array(p))[2] for p in FOOT_CORNERS[("left", "right")[s]]]
                zmin[f, s], zmax[f, s] = min(zs), max(zs)
        lifted = zmax > args.lift_h
        single = (lifted.sum(1) == 1).mean()
        flight = (lifted.sum(1) == 2).mean()
        double = ((zmin < args.ground_h).sum(1) == 2).mean()
        steps = int(np.diff(lifted.astype(int), axis=0).clip(min=0).sum())
        rows.append(dict(
            clip=path.stem, frames=T, duration=round(T / fps, 2),
            root_speed_mean=round(float(vxy.mean()), 3), root_speed_p95=round(float(np.percentile(vxy, 95)), 3),
            qd_rms=round(float(np.sqrt((qd ** 2).mean())), 3),
            qd_p95=round(float(np.percentile(np.abs(qd), 95)), 3), qd_max=round(float(np.abs(qd).max()), 3),
            jerk_rms=round(float(np.sqrt((jerk ** 2).mean())), 1),
            upper_energy=round(float((qd[:, UPPER] ** 2).mean()), 3),
            upper_range=round(float(np.ptp(q[:, UPPER], axis=0).sum()), 2),
            lower_range=round(float(np.ptp(q[:, LOWER], axis=0).sum()), 2),
            ankle_excursion=round(float(np.ptp(q[:, [4, 5, 10, 11]], axis=0).sum()), 3),
            steps=steps, single_frac=round(float(single), 3), double_frac=round(float(double), 3),
            flight_frac=round(float(flight), 4), min_base_z=round(float(root[:, 2].min()), 3),
        ))

    jerk = np.array([r["jerk_rms"] for r in rows])
    qdmax = np.array([r["qd_max"] for r in rows])
    upper = np.array([r["upper_energy"] for r in rows])
    for r in rows:
        r["score"] = round(
            -0.5 * (r["jerk_rms"] / np.median(jerk))
            - 0.5 * (r["qd_max"] / np.median(qdmax))
            + 0.8 * (r["upper_energy"] / max(np.median(upper), 1e-9))
            + 0.5 * min(r["steps"], 12) / 6.0
            + 0.3 * min(r["single_frac"], 0.4) / 0.2, 3)

    hard = [r for r in rows if r["duration"] >= 3.0 and r["steps"] >= 6 and r["single_frac"] >= 0.20
            and r["flight_frac"] <= 0.05 and r["upper_energy"] >= 1.0 and r["upper_range"] >= 10.0
            and r["jerk_rms"] <= 600.0 and r["qd_max"] <= 12.0]
    hard.sort(key=lambda r: -r["score"])
    out = dict(rows=rows, eligible=[r["clip"] for r in hard], selected=hard[0]["clip"] if hard else None,
               criteria=dict(duration=">=3 s", steps=">=6", single_support=">=20 %", flight="<=5 %",
                             upper_energy=">=1.0 rad^2/s^2", upper_range=">=10 rad",
                             jerk_rms="<=600 rad/s^3", qd_max="<=12 rad/s",
                             lift_h=args.lift_h, ground_h=args.ground_h))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))

    hdr = ["rank", "clip", "dur_s", "steps", "single", "flight", "double", "jerk", "qd_max", "upper_E", "upper_rng", "score"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for i, r in enumerate(hard[:20], 1):
        print(f"| {i} | {r['clip']} | {r['duration']} | {r['steps']} | {r['single_frac']} | "
              f"{r['flight_frac']} | {r['double_frac']} | {r['jerk_rms']} | {r['qd_max']} | "
              f"{r['upper_energy']} | {r['upper_range']} | {r['score']} |")
    print(f"\nselected: {out['selected']}  ({len(hard)} eligible of {len(rows)})  -> {args.out}")


if __name__ == "__main__":
    main()
