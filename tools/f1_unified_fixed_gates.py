"""Score saved independent fixed-reference rollouts without launching another policy.

Outputs all A/W/R gates, including missing measurements (which fail, never zero-fill).
The simulator must separately attest graph parity and physical substep diamond compliance.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from f1_acceptance_walk_run import THRESH
from f1_gait_metrics import gait_metrics

REPO = Path(__file__).resolve().parents[1]


def finite(*xs):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def score(skill, held_out, sim, geom, policy, reference):
    t = THRESH
    if skill not in {"walk", "run", "charleston", "dance"}:
        raise ValueError(f"unknown skill {skill!r}")
    gait = skill in {"walk", "run"}
    prefix = {"walk": "W", "run": "R"}.get(skill, "A")
    z, tilt = sim.get("min_base_z"), sim.get("max_tilt_rad")
    local, joint = sim.get("body_err_local_m"), sim.get("joint_err_rad")
    body_limit = t["body_heldout_mm" if held_out else "body_trained_mm"] / 1000
    flat = [geom["foot_flatness"][s]["flat_pct"] for s in ("left", "right")]
    stance = [geom["foot_flatness"][s]["frames"] for s in ("left", "right")]
    adduct = geom["stance_openness"]["both_hiproll_adducted"]["pct"]
    flatten = min(stance) >= 10 and finite(*flat) and min(flat) >= t["flat_pct"]
    roll = [g.get("roll_excursion_deg") for g in (policy, reference)]
    roll_ratio = roll[0] / roll[1] if finite(*roll) and roll[1] > 0 else None
    if gait:
        flatten = flatten and finite(roll_ratio) and t["roll_ratio"][0] <= roll_ratio <= t["roll_ratio"][1]
    n = sim.get("frames_played")
    expected = reference.get("frames")
    complete = isinstance(n, int) and n > 0 and n == expected == sim.get("frames_total") == policy.get("frames")
    if skill == "charleston":
        complete = complete and expected == 1016
    checks = [complete and sim.get("success") is True and sim.get("fell_at") is None
              and finite(z, tilt) and z > 0.25 and tilt < 0.8,
              finite(local) and local <= body_limit, finite(joint) and joint <= t["joint_rad"],
              flatten if skill != "run" else None, finite(adduct) and adduct <= t["adduct_pct"]]
    if gait:
        p50, p90 = (policy.get(f"slip_mid_drift_cm_p{k}") for k in (50, 90))
        r50 = reference.get("slip_mid_drift_cm_p50")
        a, b = (g.get("swing_apex_median_m") for g in (policy, reference))
        c, d = (g.get("cadence_steps_per_s") for g in (policy, reference))
        u, v = (g.get("speed_mean_mps") for g in (policy, reference))
        flight = policy.get("flight_pct")
        checks += [finite(p50, p90, r50) and p50 <= max(t["slip_mid_p50_cm"], t["slip_mid_ref_factor"] * r50)
                   and p90 <= t["slip_mid_p90_cm"],
                   finite(a, b, c, d) and b > 0 and d > 0 and a * 1000 >= t[f"clear_{skill}_mm"]
                   and t["clear_ratio"][0] <= a / b <= t["clear_ratio"][1]
                   and t["cadence_ratio"][0] <= c / d <= t["cadence_ratio"][1],
                   finite(u, v) and (v < t["speed_min_ref"] or abs(u - v) <= max(t["speed_abs_mps"], t["speed_rel"] * v)),
                   finite(flight) and (flight <= t["walk_flight_max_pct"] if skill == "walk" else flight >= t["run_flight_min_pct"])]
    gates = {f"{prefix}{i}": value for i, value in enumerate(checks, 1)}
    return {"gates": gates, "pose_gates_pass": all(x is True for x in checks if x is not None),
            "complete": complete, "sim": sim, "flat_pct": flat, "stance_frames": stance, "roll_ratio": roll_ratio,
            "R4_diagnostic_pass": flatten if skill == "run" else None, "adduct_pct": adduct,
            "body_limit_m": body_limit, "gait_rollout": policy, "gait_reference": reference}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", required=True, choices=("walk", "run", "charleston", "dance"))
    p.add_argument("--held-out", action="store_true")
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--motion", type=Path, required=True, help="saved simulated motion, not input reference")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    x = p.parse_args()
    geom_path = x.out.with_name(x.out.stem + "_geom.json")
    if x.out.exists() or geom_path.exists():
        p.error("choose a new output path")
    geom_cmd = [sys.executable, str(REPO / "work/d2/tools/check_motion_f1.py"), "--npz", str(x.motion),
                "--stance_min_frames", "8", "--json_out", str(geom_path)]
    if x.skill in {"walk", "run"}:
        geom_cmd += ["--gate7_mode", "loaded", "--pitch_lim", "15", "--roll_lim", "10",
                     "--loaded_head_frac", "0.15", "--loaded_tail_frac", "0.25"]
    proc = subprocess.run(geom_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if not geom_path.is_file() or proc.returncode not in (0, 1, 2):
        raise RuntimeError(f"geometry scorer failed: {proc.stdout}")
    geom = json.loads(geom_path.read_text())
    result = score(x.skill, x.held_out, json.loads(x.sim.read_text()), geom, gait_metrics(x.motion), gait_metrics(x.reference))
    # The legacy advisory drift-rate can be NaN on exactly five stance frames;
    # preserve as unavailable without changing any scored metric or gate.
    def safe(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: safe(item) for k, item in v.items()}
        if isinstance(v, (list, tuple)):
            return [safe(item) for item in v]
        return v
    x.out.write_text(json.dumps(safe(result), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"file": str(x.out), "gates": result["gates"]}))
    return 0 if result["pose_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
