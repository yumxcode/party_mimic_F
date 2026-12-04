#!/usr/bin/env python3
"""Run the four acceptance timelines (docs/acceptance_plan_cmd.md) of the cmd closed loop in one go and print
the gate table: V1 walk_speeds, V2 walk_run, V3 dance, V4 switching (+ dance), V5 latency.

    python tools/f1_cmd_eval.py --policy eval/f1_all_e6b_s0/ckpt8k/stream/<tag>_<clip>.stream.onnx \
        --generator eval/locogen_v1c/locogen.onnx --out_dir eval/cmd [--root_vel centered] [--timelines a,b]

Writes eval/cmd/<timeline>.npz + .json and eval/cmd/acceptance_cmd.json with every gate, its measured value and
pass / fail; the W1-W9 derived gait numbers are listed for reference only (not gates).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TIMELINES = ("walk_speeds", "walk_run", "dance", "switching")
# from-reset baselines of the same tracker on the dance clips (tools/f1_stream_equiv.py rollouts, baked ONNX)
BASELINE = {"dance1_subject3_255_706": {"joint_err_rad": 0.0328, "local_m": 0.0094, "max_tilt_rad": 0.534},
            "dance2_subject4_2835_2925": {"joint_err_rad": 0.0332, "local_m": 0.0092, "max_tilt_rad": 0.262},
            "dance2_subject1_352_795": {"joint_err_rad": 0.0356, "local_m": 0.0095, "max_tilt_rad": 0.466}}


def run_timeline(name, policy, generator, out_dir, root_vel, T_blend, generator_mode="locogen", cliploop_libs=None, hybrid_walk_min=1.2):
    out, js = out_dir / f"{name}.npz", out_dir / f"{name}.json"
    cmd = [sys.executable, str(REPO / "tools/f1_closed_loop.py"), "--policy", policy, "--timeline", str(REPO / f"data/testsets/cmd_timelines/{name}.json"),
           "--out", str(out), "--json", str(js), "--root_vel", root_vel, "--T_blend", str(T_blend), "--generator_mode", generator_mode]
    if generator:
        cmd += ["--generator", generator]
    if cliploop_libs:
        cmd += ["--cliploop_libs", cliploop_libs]
    if generator_mode == "hybrid":
        cmd += ["--hybrid_walk_min", str(hybrid_walk_min)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not js.exists():
        return {"error": (p.stderr or p.stdout)[-1500:]}
    return json.loads(js.read_text())


def seg(res, label):
    return next((s for s in res.get("segments", []) if s["label"] == label), None)


def gate(rows, gid, item, value, lim, ok, note=""):
    rows.append({"gate": gid, "item": item, "value": value, "limit": lim, "pass": bool(ok), "note": note})


def evaluate(results, lat_ok=True, skate=None, skate_dir=None):
    rows = []
    skate = skate or {}
    r = results.get("walk_speeds", {})
    ok_all = r.get("success", False)
    gate(rows, "V1", "walk_speeds: no fall over 48 s", r.get("success"), "no fall", ok_all)
    for lab, lim in (("walk_vx0.3", 0.20), ("walk_vx0.6", 0.20), ("walk_vx1.0", 0.20), ("walk_vx1.4", 0.30)):
        s = seg(r, lab)
        if s and "robot_err_mean" in s:
            v = s["robot_err_mean"][0]
            gate(rows, "V1", f"{lab}: |robot vx - cmd| mean", round(v, 4), lim, v <= lim and ok_all)
            sk = skate.get(lab, {})
            # no planted stance detected = not measurable = FAIL (a reference whose feet never plant is not a gait the tracker can follow)
            ok_sk = sk.get("stance_speed_mean_m_s") is not None and sk["stance_speed_mean_m_s"] <= 0.30
            gate(rows, "V1", f"{lab}: reference stance-foot skate (<= 0.30 m/s; no stance = not measurable = fail)", sk.get("stance_speed_mean_m_s"), 0.30, ok_sk,
                 note=f"slip/stance {sk.get('slip_per_stance_cm')} cm, hip swing {sk.get('hip_pitch_swing_rad')} rad")
    s = seg(r, "side_vy0.3")
    if s and "robot_err_mean" in s:
        gate(rows, "V1", "side_vy0.3: |robot vy - cmd|", round(s["robot_err_mean"][1], 4), 0.15, s["robot_err_mean"][1] <= 0.15 and ok_all)
    s = seg(r, "back_vx-0.4")
    if s and "robot_err_mean" in s:
        gate(rows, "V1", "back_vx-0.4: |robot vx - cmd|", round(s["robot_err_mean"][0], 4), 0.20, s["robot_err_mean"][0] <= 0.20 and ok_all)
    for lab in ("turn_wz0.5", "turn_wz-0.5"):
        s = seg(r, lab)
        if s and "robot_err_mean" in s:
            gate(rows, "V1", f"{lab}: |robot wz - cmd|", round(s["robot_err_mean"][2], 4), 0.15, s["robot_err_mean"][2] <= 0.15 and ok_all)
    s = seg(r, "stop")
    if s:
        v = float(np_hypot(s.get("robot_vel_mean", [9, 9])[:2]))
        gate(rows, "V1", "stop: robot speed after the transient", round(v, 3), 0.10, v <= 0.10 and ok_all)
    gate(rows, "V1", "walk_speeds: max tilt", round(r.get("max_tilt_rad", 9), 3), 0.5, r.get("max_tilt_rad", 9) <= 0.5)
    # V2
    r = results.get("walk_run", {})
    skate_run = {}
    if skate_dir:
        skr = skate_dir / "walk_run_skate.json"
        subprocess.run([sys.executable, str(REPO / "tools/f1_ref_skate.py"), "--rollout", str(skate_dir / "walk_run.npz"), "--json", str(skr), "--min_len", "3"], capture_output=True, text=True)
        if skr.exists():
            skate_run = json.loads(skr.read_text()).get("reference_stream", {})
    for lab in ("auto_run2.0", "explicit_run1.3", "run2.0"):
        sk = skate_run.get(lab, {})
        gate(rows, "V2", f"{lab}: reference stance-foot skate (run, min run 3 frames; no stance = fail)", sk.get("stance_speed_mean_m_s"), 0.30,
             sk.get("stance_speed_mean_m_s") is not None and sk["stance_speed_mean_m_s"] <= 0.30, note=f"slip/stance {sk.get('slip_per_stance_cm')} cm")
    gate(rows, "V2", "walk_run: no fall over 46 s", r.get("success"), "no fall", r.get("success", False))
    for lab, target, tol in (("auto_run2.0", 2.0, 0.4), ("auto_walk1.0", 1.0, 0.2), ("explicit_run1.3", 1.3, 0.3), ("explicit_walk1.3", 1.3, 0.3), ("run2.0", 2.0, 0.4), ("walk0.5", 0.5, 0.2)):
        s = seg(r, lab)
        if s and "robot_vel_mean" in s:
            v = s["robot_vel_mean"][0]
            gate(rows, "V2", f"{lab}: robot vx in {target} +/- {tol}", round(v, 3), f"[{target - tol:.2f}, {target + tol:.2f}]", abs(v - target) <= tol and r.get("success", False))
    for lab, target, tol in (("auto_run2.0", 2.0, 0.4), ("auto_walk1.0", 1.0, 0.2)):
        s = seg(r, lab)
        if s and "entry_time_s" in s:
            gate(rows, "V2", f"{lab}: robot speed enters {target} +/- {tol} and holds 0.5 s", s["entry_time_s"], "<= 2.0 s", s["entry_time_s"] is not None and s["entry_time_s"] <= 2.0)
    if r.get("success"):
        gate(rows, "V2", "walk_run: gait modes seen in the stream", sorted(set(sum((s.get("modes", []) for s in r.get("segments", [])), []))), "run and walk",
             {"run", "walk"} <= set(sum((s.get("modes", []) for s in r.get("segments", [])), [])))
    # V3
    r = results.get("dance", {})
    gate(rows, "V3", "dance: no fall over 44 s", r.get("success"), "no fall", r.get("success", False))
    for lab, clip in (("dance1 (from walk)", "dance1_subject3_255_706"), ("dance2 short", "dance2_subject4_2835_2925"), ("dance3 from entry 100", "dance2_subject1_352_795")):
        s = seg(r, lab)
        if s:
            b = BASELINE[clip]
            gate(rows, "V3", f"{lab}: joint error mean over joints (1 s after the switch onwards; whole segment {s['joint_err_mean_rad']:.3f}, per-frame max {s['joint_err_frame_max_steady_rad']:.3f})", round(s["joint_err_steady_rad"], 4),
                 f"<= baseline {b['joint_err_rad']} + 0.05", s["joint_err_steady_rad"] <= b["joint_err_rad"] + 0.05)
            gate(rows, "V3", f"{lab}: local body error mean (steady)", round(s["local_body_err_steady_m"], 4), f"<= baseline {b['local_m']} + 0.03", s["local_body_err_steady_m"] <= b["local_m"] + 0.03)
            gate(rows, "V3", f"{lab}: max tilt", round(s["max_tilt_rad"], 3), f"<= baseline {b['max_tilt_rad']} + 0.1", s["max_tilt_rad"] <= b["max_tilt_rad"] + 0.1)
    # V4
    sw = results.get("switching", {}).get("switches", []) + results.get("dance", {}).get("switches", [])
    settled = [s for s in sw if s.get("settle_time_s") is not None]
    frac = len([s for s in settled if s["settle_time_s"] <= 0.5]) / max(len(sw), 1)
    gate(rows, "V4", "switching + dance: no fall, no reset", results.get("switching", {}).get("success", False) and results.get("dance", {}).get("success", False), "both sessions no fall",
         results.get("switching", {}).get("success", False) and results.get("dance", {}).get("success", False))
    gate(rows, "V4", f"switches settling <= 0.5 s (n = {len(sw)})", f"{frac * 100:.0f}%", ">= 80%", frac >= 0.8)
    gate(rows, "V4", "switches with settle > 1.0 s or never", len(sw) - len([s for s in settled if s["settle_time_s"] <= 1.0]), "0", all(s.get("settle_time_s") is not None and s["settle_time_s"] <= 1.0 for s in sw))
    gate(rows, "V4", "max joint error within 1 s after a switch", round(max((s["joint_err_max_rad"] for s in sw), default=9), 3), "<= 0.5 rad", all(s["joint_err_max_rad"] <= 0.5 for s in sw))
    gate(rows, "V4", "max tilt within 1 s after a switch", round(max((s["max_tilt_rad"] for s in sw), default=9), 3), "<= 0.5 rad", all(s["max_tilt_rad"] <= 0.5 for s in sw))
    for lab, target, tol in ((f"c{c} run1.9", 1.9, 0.4) for c in range(5)):
        s = seg(results.get("switching", {}), lab)
        if s and "robot_vel_mean" in s:
            v = s["robot_vel_mean"][0]
            gate(rows, "V4", f"switching {lab}: robot vx in {target} +/- {tol}", round(v, 3), f"[{target - tol:.2f}, {target + tol:.2f}]", abs(v - target) <= tol)
    # V5
    lat = [r.get("latency_ms_per_frame", {}) for r in results.values() if r.get("latency_ms_per_frame")]
    if lat:
        g = max(l.get("generator_stream", 9) for l in lat)
        p_ = max(l.get("policy_onnx", 9) for l in lat)
        t = max(l.get("loop_total", 9) for l in lat)
        gate(rows, "V5", "generator + stream per frame", round(g, 3), "<= 1.0 ms", g <= 1.0)
        gate(rows, "V5", "policy ONNX per frame", round(p_, 3), "<= 3.0 ms", p_ <= 3.0)
        gate(rows, "V5", "closed loop per frame (incl. MuJoCo)", round(t, 3), "<= 5.0 ms", t <= 5.0)
    return rows


def np_hypot(v):
    return (float(v[0]) ** 2 + float(v[1]) ** 2) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--generator", default=None)
    ap.add_argument("--out_dir", default="eval/cmd")
    ap.add_argument("--root_vel", default="centered")
    ap.add_argument("--T_blend", type=float, default=0.6)
    ap.add_argument("--timelines", default=",".join(TIMELINES))
    ap.add_argument("--generator_mode", default="locogen", choices=("locogen", "cliploop", "hybrid"))
    ap.add_argument("--cliploop_libs", default="walk=data/motions/f1_walk,data/motions/f1_walk_cmd run=data/motions/f1_run_e1g,data/motions/f1_run_cmd")
    ap.add_argument("--no_skate", action="store_true")
    ap.add_argument("--hybrid_walk_min", type=float, default=1.2)
    a = ap.parse_args()
    out_dir = REPO / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in a.timelines.split(","):
        results[name] = run_timeline(name, a.policy, a.generator, out_dir, a.root_vel, a.T_blend, a.generator_mode, a.cliploop_libs, a.hybrid_walk_min)
        r = results[name]
        print(f"== {name}: " + ("ERROR " + r["error"][-300:] if "error" in r else f"success={r['success']} frames={r['frames']} max_tilt={r['max_tilt_rad']:.3f}"), flush=True)
    # reference stance-foot skating of the walk_speeds stream (tools/f1_ref_skate.py)
    skate = {}
    ws = out_dir / "walk_speeds.npz"
    if ws.exists() and not a.no_skate:
        sk = out_dir / "walk_speeds_skate.json"
        subprocess.run([sys.executable, str(REPO / "tools/f1_ref_skate.py"), "--rollout", str(ws), "--json", str(sk)], capture_output=True, text=True)
        if sk.exists():
            skate = json.loads(sk.read_text()).get("reference_stream", {})
    rows = evaluate(results, skate=skate, skate_dir=out_dir)
    (out_dir / "acceptance_cmd.json").write_text(json.dumps({"policy": a.policy, "generator": a.generator, "generator_mode": a.generator_mode, "root_vel": a.root_vel, "T_blend": a.T_blend,
                                                             "gates": rows, "reference_skate": skate, "results": results}, indent=1))
    n_pass = sum(r["pass"] for r in rows)
    print(f"\n{len(rows)} gate items, {n_pass} pass, {len(rows) - n_pass} fail")
    for r in rows:
        print(f"[{'PASS' if r['pass'] else 'FAIL'}] {r['gate']} | {r['item']} = {r['value']} (limit {r['limit']})")
    print("unpassed items are listed as measured; see docs/acceptance_plan_cmd.md for the gates")


if __name__ == "__main__":
    main()
