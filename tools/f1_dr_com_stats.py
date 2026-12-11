#!/usr/bin/env python3
"""Whole-body CoM spread induced by the mass / eccentric ("com") terms of a DR profile (F1, CPU MuJoCo).

The training DR randomizes the robot's mass distribution; the policy sees none of it directly. This tool
samples each profile's mass / CoM terms the way DomainRandomizer does (uniform in the configured ranges;
mjlab's pseudo-inertia draws are log-uniform in the mass scale, which this tool approximates with the
uniform scale) and reports the resulting whole-body CoM shift in the heading frame (x forward, y left, z up)
of the default standing pose: mean, std, min, max and the 5-95 % band in cm.

  python tools/f1_dr_com_stats.py --profile dr_v1 --samples 20000
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "src"))
from f1_sim2sim import f1_tables, _default_joint_pos_dict, quat_to_mat  # noqa: E402

PROFILES = {
    # name: (com_body mass scale range or None, per-link mass scale range or None, com_body ipos ranges x, y, z)
    "baseline": (None, None, ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05))),
    "dr_v1": ((0.9, 1.1), (0.9, 1.1), ((-0.04, 0.04), (-0.05, 0.05), (-0.05, 0.05))),
    "dr_v1_lite": ((0.95, 1.05), (0.95, 1.05), ((-0.025, 0.010), (-0.03, 0.03), (-0.03, 0.03))),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="dr_v1", choices=sorted(PROFILES))
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mjcf", default=str(REPO / "assets/f1/f1_party.xml"))
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()
    com_mass, link_mass, com_range = PROFILES[args.profile]
    m = mujoco.MjModel.from_xml_path(args.mjcf)
    d = mujoco.MjData(m)
    tables = f1_tables()
    names = list(tables["F1_JOINT_NAMES"])
    for k, v in _default_joint_pos_dict().items():
        for n in names:
            if re.fullmatch(k, n):
                d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)
    cb = m.body("lumbar_pitch_link").id
    bodies = [b for b in range(1, m.nbody)]
    mass0 = m.body_mass[bodies].copy()
    ipos0 = m.body_ipos[bodies].copy()
    xpos = d.xpos[bodies].copy()
    xmat = d.xmat[bodies].reshape(-1, 3, 3).copy()
    # the com_body's own mass / CoM index inside the sample vectors
    ci = bodies.index(cb)
    rng = np.random.default_rng(args.seed)
    n = args.samples
    ms = np.ones((n, len(bodies)))
    if link_mass is not None:
        ms *= rng.uniform(link_mass[0], link_mass[1], (n, len(bodies)))
    if com_mass is not None:
        ms[:, ci] = rng.uniform(com_mass[0], com_mass[1], n)
    off = np.zeros((n, 3))
    for k, (lo, hi) in enumerate(com_range):
        off[:, k] = rng.uniform(lo, hi, n)
    # whole-body CoM in world for each sample (vectorized over samples; FK fixed at the default pose)
    base = np.einsum("bij,bj->bi", xmat, ipos0) + xpos  # (nb, 3) CoM of every body in world at scale 1
    w = mass0[None, :] * ms  # (n, nb)
    com = (w @ base) / w.sum(1, keepdims=True)
    com += (w[:, ci][:, None] * (off @ xmat[ci].T)) / w.sum(1, keepdims=True)
    com0 = (mass0 @ base) / mass0.sum()
    R0 = quat_to_mat(d.qpos[3:7])
    yaw = np.arctan2(R0[1, 0], R0[0, 0])
    H = np.array([[np.cos(yaw), np.sin(yaw), 0.0], [-np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    shift = (com - com0) @ H.T * 100.0  # cm, heading frame
    res = dict(profile=args.profile, samples=n, total_mass_kg=round(float(mass0.sum()), 4),
               whole_body_com_cm={}, com_body_mass_frac=round(float(mass0[ci] / mass0.sum()), 4))
    for k, ax in enumerate("xyz"):
        s = shift[:, k]
        res["whole_body_com_cm"][ax] = dict(mean=round(float(s.mean()), 3), std=round(float(s.std()), 3),
                                            min=round(float(s.min()), 3), max=round(float(s.max()), 3),
                                            p5=round(float(np.percentile(s, 5)), 3), p95=round(float(np.percentile(s, 95)), 3))
    res["whole_body_com_norm_cm"] = dict(mean=round(float(np.linalg.norm(shift, axis=1).mean()), 3),
                                         p95=round(float(np.percentile(np.linalg.norm(shift, axis=1), 95)), 3))
    print(json.dumps(res, indent=1))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
