#!/usr/bin/env python3
"""Walk / run acceptance (docs/acceptance_plan_walk_run.md, pre-registered W1-W9 / R1-R9) on MuJoCo sim2sim.

For each clip of the plan file ({"clips": [{"clip": name, "kind": "trained"|"held-out", "skill": "walk"|"run"}]}):
  1. tools/f1_sim2sim.py replays <tag>_<clip>.onnx -> rollout npz + <clip>_motion.npz + metrics json
  2. tools/check_motion_f1.py on the motion npz -> A4 (stance foot flatness) / A5 (hip-roll adduction),
     same path as the dance acceptance (stance run 8 frames @ 50 Hz = 5 @ 30 fps; 5-frame row = sensitivity)
  3. tools/f1_gait_metrics.py on the policy motion npz and on the reference npz -> slip / stepping / speed /
     flight gates (W6-W9 / R6-R9)
Thresholds live in THRESH below and are cross-checked against the plan's table; they are never adjusted here.

Usage:
  python tools/f1_acceptance_walk_run.py --onnx_dir eval/f1_walk_s0 --tag f1_walk_s0 \
      --plan docs/walk_run_accept_clips.json --ref_dir data/testsets/f1_walk_accept --out eval/f1_walk_s0/acceptance
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PLAN = REPO / "docs" / "acceptance_plan_walk_run.md"

THRESH = {  # docs/acceptance_plan_walk_run.md section 2
    "body_trained_mm": 50.0, "body_heldout_mm": 80.0, "joint_rad": 0.20, "flat_pct": 90.0, "adduct_pct": 3.0,
    "slip_mid_p50_cm": 4.0, "slip_mid_p90_cm": 12.0, "slip_mid_ref_factor": 2.0,
    "clear_walk_mm": 30.0, "clear_run_mm": 40.0, "clear_ratio": [0.6, 1.4], "cadence_ratio": [0.8, 1.25],
    "speed_abs_mps": 0.15, "speed_rel": 0.15, "speed_min_ref": 0.3,
    "walk_flight_max_pct": 3.0, "run_flight_min_pct": 3.5,
    # plan rev v4 (user-authorized, 2026-12-01): flatness evaluated on the loaded phase of each stance run
    # (heel-strike / roll-off excluded) with wider sole-angle limits, and the policy must keep the reference's roll
    "flat_pitch_deg": 15.0, "flat_roll_deg": 10.0, "roll_ratio": [0.5, 2.5],  # plan rev v5 (walk + dance scope)
}
# dance-line (rev v1-v3) flatness口径, used when --gate7_mode stance (default): all stance frames, 10 / 8 deg
THRESH_STANCE_LIMITS = {"flat_pitch_deg": 10.0, "flat_roll_deg": 8.0}


def check_plan_thresholds() -> None:
    txt = PLAN.read_text()
    checks = [
        (r"训练段 ≤ \*\*(\d+) mm\*\*；held-out ≤ \*\*(\d+) mm\*\*", ["body_trained_mm", "body_heldout_mm"]),
        (r"关节跟踪误差 \| ≤ \*\*([\d.]+) rad\*\*", ["joint_rad"]),
        (r"左右脚均 ≥ \*\*(\d+)%\*\*", ["flat_pct"]),
        (r"同时内收帧占比 \| ≤ \*\*(\d+)%\*\*", ["adduct_pct"]),
        (r"中位 ≤ \*\*(\d+) cm\*\* 且 p90 ≤ \*\*(\d+) cm\*\*", ["slip_mid_p50_cm", "slip_mid_p90_cm"]),
        (r"中位）≥ \*\*(\d+) mm\*\*", ["clear_walk_mm"]),
        (r"\[0\.6, 1\.4\]", None), (r"\[0\.8, 1\.25\]", None),
        (r"max\(\*\*([\d.]+) m/s\*\*, (\d+)%\)", ["speed_abs_mps", "speed_rel_pct"]),
        (r"帧占比 ≤ \*\*([\d.]+)%\*\*", ["walk_flight_max_pct"]),
        (r"帧占比 ≥ \*\*([\d.]+)%\*\*", ["run_flight_min_pct"]),
        (r"抬腿下限 \*\*(\d+) mm\*\*", ["clear_run_mm"]),
    ]
    if getattr(check_plan_thresholds, "mode", "stance") == "loaded":
        checks += [
            (r"支撑段去首 \*\*15%\*\*/尾 \*\*25%\*\*[^|]*pitch ≤ \*\*(\d+)°\*\*[^|]*roll ≤ \*\*(\d+)°\*\*", ["flat_pitch_deg", "flat_roll_deg"]),
            (r"滚动幅度比[^|]*\[(\d\.\d+), (\d\.\d+)\]", ["roll_ratio_lo", "roll_ratio_hi"]),
        ]
    for pat, keys in checks:
        m = re.search(pat, txt)
        if not m:
            raise SystemExit(f"plan text changed: pattern {pat!r} not found in {PLAN}")
        if keys:
            for g, k in zip(m.groups(), keys):
                v = float(g)
                if k == "speed_rel_pct":
                    v /= 100.0
                    k = "speed_rel"
                if k == "roll_ratio_lo":
                    if abs(THRESH["roll_ratio"][0] - v) > 1e-9:
                        raise SystemExit("plan roll ratio lo differs")
                    continue
                if k == "roll_ratio_hi":
                    if abs(THRESH["roll_ratio"][1] - v) > 1e-9:
                        raise SystemExit("plan roll ratio hi differs")
                    continue
                if abs(THRESH[k] - v) > 1e-9:
                    raise SystemExit(f"plan threshold {k}={v} differs from this script's {THRESH[k]}")


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, text=True, capture_output=True)


def gait(py: str, npz: Path, out: Path) -> dict:
    p = run([py, str(REPO / "tools" / "f1_gait_metrics.py"), "--npz", str(npz), "--json", str(out)])
    if p.returncode != 0 or not out.exists():
        raise RuntimeError("gait metrics failed: " + (p.stderr or p.stdout)[-600:])
    return json.loads(out.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx_dir", default="", help="directory of baked per-clip ONNX files <tag>_<clip>.onnx (unless --deploy_onnx)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--plan", required=True, help="JSON {clips: [{clip, kind, skill}]}")
    ap.add_argument("--ref_dir", action="append", default=[], help="directory holding the reference npz (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stance_min_frames", type=int, default=8)
    ap.add_argument("--skill", default="", help="evaluate only this skill's clips (walk | run); default: all")
    ap.add_argument("--loaded_head_frac", type=float, default=0.15, help="plan rev v5: heel-strike fraction excluded from the W4 flatness window (same as door 7)")
    ap.add_argument("--loaded_tail_frac", type=float, default=0.25, help="plan rev v5: roll-off fraction excluded from the W4 flatness window (same as door 7)")
    ap.add_argument("--gate7_mode", choices=("stance", "loaded"), default="stance",
                    help="W4/R4 flatness phase: stance (plan rev v1-v3, 10/8 deg) or loaded (plan rev v4, 15/10 deg + roll ratio)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--deploy_onnx", default=None,
                    help="judge a deploy ONNX (tools/export_deploy_onnx.py: raw inputs proprio / root_quat_hist / "
                         "ref_joint_pos / ref_root) instead of per-clip baked ONNX files: step 1 replays each clip's "
                         "reference npz with tools/f1_deploy_check.py; --onnx_dir / --tag are then unused")
    args = ap.parse_args()
    assert args.deploy_onnx or (args.onnx_dir and args.tag), "--onnx_dir and --tag (baked ONNX files) or --deploy_onnx"
    if args.gate7_mode == "loaded":
        check_plan_thresholds.mode = "loaded"
        check_plan_thresholds.window = (args.loaded_head_frac, args.loaded_tail_frac)
    check_plan_thresholds()
    th = dict(THRESH)
    if args.gate7_mode == "stance":
        th.update(THRESH_STANCE_LIMITS)
    flat_lims = (["--pitch_lim", str(th["flat_pitch_deg"]), "--roll_lim", str(th["flat_roll_deg"]), "--gate7_mode", args.gate7_mode,
                  "--loaded_head_frac", str(args.loaded_head_frac), "--loaded_tail_frac", str(args.loaded_tail_frac)]
                 if args.gate7_mode == "loaded" else [])
    clips = json.loads(Path(args.plan).read_text())["clips"]
    if args.skill:
        clips = [c for c in clips if c["skill"] == args.skill]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    py = args.python
    rows = []
    all_pass = True
    for c in clips:
        clip, kind, skill = c["clip"], c["kind"], c["skill"]
        ref = next((Path(d) / f"{clip}.npz" for d in args.ref_dir if (Path(d) / f"{clip}.npz").exists()), None)
        if ref is None:
            rows.append({"clip": clip, "skill": skill, "kind": kind, "error": "reference npz not found", "pass": False})
            all_pass = False
            continue
        stem = out / clip
        if args.deploy_onnx:
            p = run([py, str(REPO / "tools" / "f1_deploy_check.py"), "--onnx", args.deploy_onnx, "--motion", str(ref),
                     "--out", f"{stem}.npz", "--json", f"{stem}.json"])
        else:
            onnx = Path(args.onnx_dir) / f"{args.tag}_{clip}.onnx"
            if not onnx.exists():
                rows.append({"clip": clip, "skill": skill, "kind": kind, "error": f"missing {onnx}", "pass": False})
                all_pass = False
                continue
            p = run([py, str(REPO / "tools" / "f1_sim2sim.py"), "--onnx", str(onnx), "--out", f"{stem}.npz", "--json", f"{stem}.json"])
        if p.returncode != 0 or not Path(f"{stem}.json").exists():
            rows.append({"clip": clip, "skill": skill, "kind": kind, "error": (p.stderr or p.stdout)[-800:], "pass": False})
            all_pass = False
            continue
        sim = json.loads(Path(f"{stem}.json").read_text())
        g = {}
        for n in sorted({args.stance_min_frames, 5}):
            r = run([py, str(REPO / "tools" / "check_motion_f1.py"), "--npz", f"{stem}_motion.npz", "--fps", "50",
                     "--stance_min_frames", str(n), "--json_out", f"{stem}_gates_smf{n}.json"] + flat_lims)
            if r.returncode not in (0, 1, 2) or not Path(f"{stem}_gates_smf{n}.json").exists():
                rows.append({"clip": clip, "skill": skill, "kind": kind, "error": "check_motion_f1 failed: " + (r.stderr or r.stdout)[-800:], "pass": False})
                break
            g[n] = json.loads(Path(f"{stem}_gates_smf{n}.json").read_text())
        if args.stance_min_frames not in g:
            all_pass = False
            continue
        gg = g[args.stance_min_frames]
        gp = gait(py, Path(f"{stem}_motion.npz"), Path(f"{stem}_gait_policy.json"))
        gr = gait(py, ref, Path(f"{stem}_gait_ref.json"))
        flat_l, flat_r = gg["foot_flatness"]["left"]["flat_pct"], gg["foot_flatness"]["right"]["flat_pct"]
        st_frames = [gg["foot_flatness"]["left"]["frames"], gg["foot_flatness"]["right"]["frames"]]
        a4_valid = min(st_frames) >= 10
        adduct = gg["stance_openness"]["both_hiproll_adducted"]["pct"]
        body_mm = sim["body_err_local_m"] * 1000.0
        body_lim = th["body_heldout_mm"] if kind == "held-out" else th["body_trained_mm"]
        drift50 = (gp.get("slip_mid_drift_cm_p50") or 0.0)
        drift90 = (gp.get("slip_mid_drift_cm_p90") or 0.0)
        ref50 = (gr.get("slip_mid_drift_cm_p50") or 0.0)
        speed50 = gp.get("slip_interior_p50") if gp.get("slip_interior_p50") is not None else 0.0  # diagnostic only
        clear_p, clear_r = gp.get("swing_apex_median_m"), gr.get("swing_apex_median_m")
        cad_p, cad_r = gp.get("cadence_steps_per_s") or 0.0, gr.get("cadence_steps_per_s") or 0.0
        clear_min = th["clear_walk_mm"] if skill == "walk" else th["clear_run_mm"]
        clear_ok = (clear_p is not None and clear_p * 1000 >= clear_min)
        if clear_p is not None and clear_r:
            clear_ok = clear_ok and th["clear_ratio"][0] <= clear_p / clear_r <= th["clear_ratio"][1]
        cad_ok = cad_r > 0 and th["cadence_ratio"][0] <= cad_p / cad_r <= th["cadence_ratio"][1]
        vp, vr = gp.get("speed_mean_mps") or 0.0, gr.get("speed_mean_mps") or 0.0
        speed_ok = (vr < th["speed_min_ref"]) or abs(vp - vr) <= max(th["speed_abs_mps"], th["speed_rel"] * vr)
        flight = gp.get("flight_pct") or 0.0
        roll_ok = True
        if args.gate7_mode == "loaded":
            # the policy must keep the reference's heel-toe roll: median sole-pitch excursion per stance run,
            # policy / reference within the plan's ratio band (a flattened shuffle fails this)
            ex_p, ex_r = gp.get("roll_excursion_deg"), gr.get("roll_excursion_deg")
            roll_ratio_v = (ex_p / ex_r) if (ex_p is not None and ex_r) else None
            roll_ok = roll_ratio_v is not None and th["roll_ratio"][0] <= roll_ratio_v <= th["roll_ratio"][1]
        else:
            roll_ratio_v = None
        checks = {
            "fall": bool(sim["success"]),
            "body_err": body_mm <= body_lim,
            "joint_err": sim["joint_err_rad"] <= th["joint_rad"],
            "foot_flat": bool(a4_valid and min(flat_l, flat_r) >= th["flat_pct"] and roll_ok),
            "hiproll_adduct": adduct <= th["adduct_pct"],
            "slip": drift50 <= max(th["slip_mid_p50_cm"], th["slip_mid_ref_factor"] * ref50) and drift90 <= th["slip_mid_p90_cm"],
            "stepping": bool(clear_ok and cad_ok),
            "speed": bool(speed_ok),
            "flight": (flight <= th["walk_flight_max_pct"]) if skill == "walk" else (flight >= th["run_flight_min_pct"]),
        }
        names = (["W%d" % (i + 1) for i in range(9)] if skill == "walk" else ["R%d" % (i + 1) for i in range(9)])
        ok = all(checks.values())
        all_pass &= ok
        rows.append({
            "clip": clip, "skill": skill, "kind": kind, "frames_played": sim["frames_played"], "frames_total": sim["frames_total"],
            "fell_at": sim["fell_at"], "min_base_z": sim["min_base_z"], "max_tilt_rad": sim["max_tilt_rad"],
            "body_err_mm": body_mm, "body_err_limit_mm": body_lim, "joint_err_rad": sim["joint_err_rad"], "world_body_err_m": sim["body_err_m"],
            "flat_pct": [flat_l, flat_r], "flat_limit": th["flat_pct"], "flat_limits_deg": [th["flat_pitch_deg"], th["flat_roll_deg"]],
            "flat_mode": args.gate7_mode, "flat_window": [args.loaded_head_frac, args.loaded_tail_frac], "roll_excursion_deg": [gp.get("roll_excursion_deg"), gr.get("roll_excursion_deg")], "roll_ratio": roll_ratio_v,
            "roll_ratio_limit": th["roll_ratio"] if args.gate7_mode == "loaded" else None,
            "stance_frames": st_frames, "flat_valid": a4_valid,
            "flat_sensitivity_smf5": [g.get(5, {}).get("foot_flatness", {}).get("left", {}).get("flat_pct"), g.get(5, {}).get("foot_flatness", {}).get("right", {}).get("flat_pct")],
            "adduct_pct": adduct, "adduct_limit": th["adduct_pct"],
            "slip_mid_drift_cm": [drift50, drift90], "slip_speed_p50_mps": speed50, "slip_limits": [th["slip_mid_p50_cm"], th["slip_mid_p90_cm"], th["slip_mid_ref_factor"]],
            "slip_ref_mid_drift_cm": [ref50, gr.get("slip_mid_drift_cm_p90")],
            "clearance_m": [clear_p, clear_r], "clearance_min_mm": clear_min, "cadence": [cad_p, cad_r],
            "speed_mps": [vp, vr], "flight_pct": [flight, gr.get("flight_pct")],
            "gates": dict(zip(names, checks.values())), "gate_order": list(checks.keys()), "gate_names": names, "pass": ok,
        })
    res = {"tag": args.tag, "onnx_dir": args.onnx_dir, "plan": args.plan, "thresholds": th, "clips": rows, "pass": all_pass}
    (out / "acceptance.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    L = [f"# Sim2sim acceptance — {args.tag} ({'walk' if all(c['skill']=='walk' for c in clips) else 'run' if all(c['skill']=='run' for c in clips) else 'walk+run'} gates of docs/acceptance_plan_walk_run.md)", "",
         f"Overall: **{'PASS' if all_pass else 'FAIL'}**", "",
         "| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            L.append(f"| {r['clip']} | {r['kind']} | — | error: {r['error'][:100]} | | | | | | | | | | | ✗ |")
            continue
        failed = [k for k, v in r["gates"].items() if not v]
        fmt = lambda x, s="%.1f": ("—" if x is None else s % x)
        L.append(f"| {r['clip']} | {r['kind']} | {r['frames_played']}/{r['frames_total']} | {'FELL@' + str(r['fell_at']) if not r['gates'][r['gate_names'][0]] else 'no'} | "
                 f"{r['body_err_mm']:.1f} ({r['body_err_limit_mm']:.0f}) | {r['joint_err_rad']:.3f} | "
                 f"{r['flat_pct'][0]:.1f}/{r['flat_pct'][1]:.1f} ({r['flat_limit']:.0f}){'' if r['flat_valid'] else ' INVALID'}{' (roll x%.2f)' % r['roll_ratio'] if r.get('roll_ratio') is not None else ''} | {r['adduct_pct']:.2f} | "
                 f"{r['slip_mid_drift_cm'][0]:.1f}/{r['slip_mid_drift_cm'][1]:.1f} (ref {r['slip_ref_mid_drift_cm'][0]:.1f}/{r['slip_ref_mid_drift_cm'][1]:.1f}) | {r['slip_speed_p50_mps']:.3f} | "
                 f"{fmt(r['clearance_m'][0] if r['clearance_m'][0] is not None else None, '%.1f') and (100*r['clearance_m'][0] if r['clearance_m'][0] is not None else None)} / {fmt(100*r['clearance_m'][1] if r['clearance_m'][1] is not None else None)} ({r['clearance_min_mm']:.0f}mm) | "
                 f"{r['cadence'][0]:.2f}/{r['cadence'][1]:.2f} | {r['speed_mps'][0]:.2f}/{r['speed_mps'][1]:.2f} | {r['flight_pct'][0]:.1f}/{fmt(r['flight_pct'][1])} | {','.join(failed) if failed else '—'} {'✓' if r['pass'] else '✗'} |")
    (out / "acceptance.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
