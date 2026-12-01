#!/usr/bin/env python3
"""Zero-budget diagnostics for the rev-v4 derived gait gates (drift review 2026-12-01).

D1  Reference perturbation: feed the roll REFERENCE itself, perturbed at the tracker's measured precision
    (joint noise 0.03 rad RMS smoothed over 3 frames on the leg joints, root xy random walk ~1 cm, root z +-5 mm)
    plus an optional systematic sole-pitch offset at landing / toe-off (+-tilt on the ankle-pitch joints over the
    first / last 15 % of each stance run) through the SAME tools the acceptance uses (check_motion_f1 loaded mode,
    f1_gait_metrics) and the SAME gate expressions (W4/R4 loaded flatness + roll ratio, W6/R6 slip, W7 cadence,
    W8/R9 flight). If the perturbed reference fails the gate too, the gate sits inside the tracker's error budget.
D2  Phase residuals policy vs reference (E7 last.pt): stance length, sole pitch at landing / toe-off, flight.
D3  Contact-threshold sensitivity of the stance segmentation (B3 W7): contact_h 2/3/4/5 cm -> stance segments,
    double-support ratio for the policy motion and the reference.

Usage: .venv311/bin/python work/diag_gait_gates.py  (writes work/diag_gait_gates.json)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import f1_gait_metrics as GM  # noqa: E402

PY = sys.executable
PLAN = json.load(open(REPO / "docs/walk_run_accept_clips.json"))
CLIPS = PLAN["clips"] if isinstance(PLAN, dict) else PLAN
REFS = {"walk": ["data/testsets/f1_walk_accept_roll", "data/testsets/f1_walk_holdout_roll"],
        "run": ["data/testsets/f1_run_accept_roll", "data/testsets/f1_run_holdout_roll"]}
# plan thresholds (docs/acceptance_plan_walk_run.md rev v4; THRESH in tools/f1_acceptance_walk_run.py)
TH = dict(flat_pct=90.0, roll_ratio=(0.5, 1.5), slip_p50=4.0, slip_p90=12.0, slip_ref_factor=2.0, cadence_ratio=(0.8, 1.25),
          run_flight_min=3.5, walk_flight_max=3.0)
OUT = REPO / "work/diag_perturb"
OUT.mkdir(exist_ok=True)
LEG = [i for i, n in enumerate(GM.load_names(REPO / "F1_29DOF/mjcf/f1_29dof.xml")) if any(k in n for k in ("ankle", "knee", "hip"))] if hasattr(GM, "load_names") else None


def names_of(npz: Path) -> list[str]:
    return [str(x) for x in np.load(npz)["joint_names"]]


def ankle_pitch_idx(names: list[str]) -> dict[str, int]:
    return {s: names.index(f"{s}_ankle_pitch_joint") for s in ("left", "right")}


def stance_runs(ref: Path, contact_h: float = 0.03) -> dict[str, list[tuple[int, int]]]:
    m = GM.sole_corners(ref, contact_h)
    out = {}
    for s in ("left", "right"):
        mask = m["sole_min"][s] <= contact_h
        out[s] = GM.runs_of(mask, 5)
    return out


def perturb(ref: Path, dst: Path, seed: int, joint_sigma: float, root_xy_m: float, tilt_deg: float) -> None:
    d = np.load(ref)
    names = names_of(ref)
    jp = d["joint_pos"].astype(np.float64).copy()
    pos = d["body_pos_w"].astype(np.float64).copy()
    T = len(jp)
    rng = np.random.default_rng(seed)
    leg = [i for i, n in enumerate(names) if any(k in n for k in ("ankle", "knee", "hip")) and "hip_yaw" not in n]
    if joint_sigma > 0:
        noise = rng.normal(0, joint_sigma, size=(T, len(leg)))
        noise = np.convolve(noise.T.ravel(), np.ones(3) / 3, mode="same").reshape(len(leg), T).T  # 3-frame smoothing per joint
        jp[:, leg] += noise
    if root_xy_m > 0:
        walk = np.cumsum(rng.normal(0, root_xy_m / np.sqrt(T), size=(T, 2)), axis=0)
        walk -= walk.mean(axis=0)
        pos[:, 0, :2] += walk
        pos[:, 0, 2] += rng.normal(0, 0.005, size=T)
    if tilt_deg > 0 and T > 0:
        ap = ankle_pitch_idx(names)
        runs = stance_runs(ref)
        for s, rl in runs.items():
            for a, b in rl:
                n = b - a
                k = max(1, int(round(0.15 * n)))
                ramp = np.linspace(tilt_deg, 0, k)
                # landing: heel-first (+tilt on ankle pitch), toe-off: toe-down last (-tilt): sign chosen so the sole-pitch excursion grows
                jp[a:a + k, ap[s]] += np.deg2rad(ramp)
                jp[b - k:b, ap[s]] -= np.deg2rad(ramp[::-1])
    out = {k: d[k] for k in d.files}
    out.update(joint_pos=jp, body_pos_w=pos, body_quat_w=d["body_quat_w"])
    np.savez(dst, **out)


def evaluate(motion: Path, ref: Path, skill: str, tag: str) -> dict:
    gjson = OUT / f"{tag}_gates.json"
    p = subprocess.run([PY, str(REPO / "tools/check_motion_f1.py"), "--npz", str(motion), "--fps", "50", "--stance_min_frames", "8",
                        "--pitch_lim", "15", "--roll_lim", "10", "--gate7_mode", "loaded", "--json_out", str(gjson)], capture_output=True, text=True)
    if not gjson.exists():
        return {"error": (p.stderr or p.stdout)[-300:]}
    gg = json.loads(gjson.read_text())
    gp = GM.gait_metrics(motion)
    gr = GM.gait_metrics(ref)
    fl, fr = gg["foot_flatness"]["left"]["flat_pct"], gg["foot_flatness"]["right"]["flat_pct"]
    ex_p, ex_r = gp.get("roll_excursion_deg"), gr.get("roll_excursion_deg")
    ratio = (ex_p / ex_r) if (ex_p and ex_r) else None
    d50, d90 = gp.get("slip_mid_drift_cm_p50") or 0, gp.get("slip_mid_drift_cm_p90") or 0
    r50 = gr.get("slip_mid_drift_cm_p50") or 0
    cad_p, cad_r = gp.get("cadence_steps_per_s") or 0, gr.get("cadence_steps_per_s") or 0
    cad = cad_p / cad_r if cad_r else None
    flight = gp.get("flight_pct") or 0
    g4 = bool(min(fl, fr) >= TH["flat_pct"] and ratio is not None and TH["roll_ratio"][0] <= ratio <= TH["roll_ratio"][1])
    g6 = bool(d50 <= max(TH["slip_p50"], TH["slip_ref_factor"] * r50) and d90 <= TH["slip_p90"])
    g7 = bool(cad is not None and TH["cadence_ratio"][0] <= cad <= TH["cadence_ratio"][1])
    g8 = bool(flight <= TH["walk_flight_max"]) if skill == "walk" else bool(flight >= TH["run_flight_min"])
    return {"flat": [fl, fr], "roll_exc": [ex_p, ex_r], "ratio": ratio, "slip": [d50, d90], "cadence": cad, "flight": flight,
            "flight_ref": gr.get("flight_pct"), "W4": g4, "W6": g6, "W7": g7, "W8" if skill == "walk" else "R9": g8,
            "stance_runs": {s: len(v) for s, v in stance_runs(motion).items()}}


def main() -> None:
    res = {"D1": [], "D2": [], "D3": []}
    variants = [("ref", 0, 0, 0), ("noise", 0.03, 0.01, 0), ("noise+tilt3", 0.03, 0.01, 3), ("noise+tilt6", 0.03, 0.01, 6), ("noise+tilt9", 0.03, 0.01, 9)]
    for c in CLIPS:
        clip, skill = c["clip"], c["skill"]
        ref = next((Path(d) / f"{clip}.npz" for d in REFS[skill] if (REPO / d / f"{clip}.npz").exists()), None)
        if ref is None:
            continue
        for vname, js, xy, tilt in variants:
            dst = OUT / f"{clip}_{vname}.npz"
            if vname != "ref":
                perturb(ref, dst, seed=__import__("zlib").crc32(clip.encode()), joint_sigma=js, root_xy_m=xy, tilt_deg=tilt)
            else:
                dst = ref
            r = evaluate(dst, ref, skill, f"{clip}_{vname}")
            r.update(clip=clip, skill=skill, variant=vname)
            res["D1"].append(r)
    # D3 on the E7b B3 clip (policy motion from the last.pt acceptance)
    pol = REPO / "eval/f1_walk_roll_s0/acceptance_v4/B3_walk1_weichai_f1_29_motion.npz"
    ref = REPO / "data/testsets/f1_walk_accept_roll/B3_walk1_weichai_f1_29.npz"
    if pol.exists():
        for h in (0.02, 0.03, 0.04, 0.05):
            for nm, pth in (("policy", pol), ("ref", ref)):
                m = GM.sole_corners(pth, h)
                st = {s: (m["sole_min"][s] <= h) for s in ("left", "right")}
                runs = {s: GM.runs_of(st[s], 5) for s in st}
                ds = float((st["left"] & st["right"]).mean() * 100)
                res["D3"].append({"contact_h": h, "traj": nm, "stance_runs_L": len(runs["left"]), "stance_runs_R": len(runs["right"]),
                                  "mean_stance_frames": float(np.mean([b - a for s in runs for a, b in runs[s]])) if any(runs.values()) else None,
                                  "double_support_pct": ds})
        # D2 phase residuals on B3 and on the run clip with the largest stance excess
        names = names_of(ref)
        ap = ankle_pitch_idx(names)
        for tag, pth, rpth in (("B3_walk", pol, ref),
                               ("LAFAN_run", REPO / "eval/f1_run_roll_s0/ckpt8k/acceptance_v4/LAFAN_run_moderate_s2_weichai_f1_29_motion.npz", REPO / "data/testsets/f1_run_accept_roll/LAFAN_run_moderate_s2_weichai_f1_29.npz")):
            if not pth.exists():
                continue
            for nm, q in (("policy", pth), ("ref", rpth)):
                m = GM.sole_corners(q, 0.03)
                st = {s: (m["sole_min"][s] <= 0.03) for s in ("left", "right")}
                runs = {s: GM.runs_of(st[s], 5) for s in st}
                d = np.load(q)
                pitch = np.deg2rad(1) * np.zeros(len(d["joint_pos"]))
                rec = {"traj": nm, "stance_frames_mean": float(np.mean([b - a for s in runs for a, b in runs[s]])),
                       "stance_frac_pct": float((st["left"] | st["right"]).mean() * 100), "flight_pct": float(((~st["left"]) & (~st["right"])).mean() * 100)}
                for s in ("left", "right"):
                    land = [np.degrees(d["joint_pos"][a:a + max(1, (b - a) * 15 // 100), ap[s]].mean()) for a, b in runs[s]]
                    off = [np.degrees(d["joint_pos"][b - max(1, (b - a) * 15 // 100):b, ap[s]].mean()) for a, b in runs[s]]
                    rec[f"ankle_pitch_land_{s[0]}"] = float(np.mean(land)) if land else None
                    rec[f"ankle_pitch_off_{s[0]}"] = float(np.mean(off)) if off else None
                res["D2"].append({"clip": tag, **rec})
    (REPO / "work/diag_gait_gates.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print("D1 reference perturbation (W4/R4 = loaded flatness + roll ratio):")
    for vname, *_ in variants:
        rows = [r for r in res["D1"] if r["variant"] == vname and "error" not in r]
        if not rows:
            continue
        print(f"  {vname:13s} pass W4/R4 {sum(r['W4'] for r in rows)}/{len(rows)}  ratio {min(r['ratio'] for r in rows if r['ratio']):.2f}-{max(r['ratio'] for r in rows if r['ratio']):.2f}"
              f"  flat-min {min(min(r['flat']) for r in rows):.0f}  W6 {sum(r['W6'] for r in rows)}  W7 {sum(r['W7'] for r in rows)}  flight-gate {sum(r['W8'] if r['skill']=='walk' else r['R9'] for r in rows)}"
              f"  errors {sum(1 for r in res['D1'] if r['variant']==vname and 'error' in r)}")
    print("D2 phase residuals:", json.dumps(res["D2"], indent=0, ensure_ascii=False))
    print("D3 contact threshold sensitivity:", json.dumps(res["D3"], indent=0, ensure_ascii=False))


if __name__ == "__main__":
    main()
