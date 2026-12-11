#!/usr/bin/env python3
"""Markdown tables of the sim2real fix-#2 evaluation (old vs new policies) from tools/f1_sim2real_metrics.py v2 JSONs.

Reads <dir>/<tag>__<condition>.json (scripts/f1_ucloud_eval_fix2.sh) for the tags given on the command line and
prints one markdown table per test group; --out_json also writes the consolidated numbers.

usage: python tools/f1_s2r_tables.py --dir eval/f1_sim2real_fix2/ucloud \
          --tag old="A22 delivery (dr_v1 a50)" --tag f1_dance_dr_v1_rL2_a50_s0_ucloud="R L2" ... [--out_json x.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PITCH = ["-2.0", "-1.0", "-0.5", "-0.25", "-0.1", "-0.05", "-0.02", "0.02", "0.05", "0.1", "0.25", "0.5", "1.0", "2.0"]
FRIC = ["0.7", "0.6", "0.5", "0.4", "0.3"]


def load(d: Path, tag: str, cond: str) -> dict | None:
    p = d / f"{tag}__{cond}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(x, nd=3, scale=1.0):
    return "-" if x is None else f"{x * scale:+.{nd}f}" if nd == 1 and scale != 1.0 else f"{x * scale:.{nd}f}"


def slip_mean(d: dict, key: str, feet=("left", "right")):
    v = [d["v2"]["slip"][s].get(key) for s in feet]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def cell(d: dict | None, kind: str) -> str:
    if d is None:
        return "n/a"
    if kind == "status":
        return "ok" if d["success"] else f"FELL@{d['fell_at']}"
    if not d["success"]:
        return f"FELL@{d['fell_at']}"
    if kind == "track":
        return f"{d['joint_err_rad']:.4f} / {d['body_err_local_m'] * 1000:.1f} / {d['per_phase']['single_support'].get('ankle_err_ref_mean', float('nan')):.4f}"
    if kind == "pose":
        return f"{d['pitch_rel_mean_deg']:+.2f} / {d['com_x_rel_mean_m'] * 100:+.2f}"
    if kind == "vbias":
        return f"{d['v2']['drift_robot']['vel_bias_fwd_cms']:+.1f}"
    if kind == "slip":
        return f"{slip_mean(d, 'slip_per_stance_cm_mean'):.2f} / {slip_mean(d, 'slip_speed_mean_cms'):.1f}"
    if kind == "drift":
        dr = d["v2"]["drift_robot"]
        return f"{dr['end_norm_cm']:.1f} / {dr['per_step_drift_fwd_cm_absmean']:.2f}"
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", action="append", required=True, help="tag=label (repeatable; first = control)")
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    tags = [t.split("=", 1) for t in args.tag]
    out = {}

    def head(title: str, cols=("policy",)):
        print(f"\n**{title}**\n")
        print("| " + " | ".join(list(cols) + [lab for _, lab in tags]) + " |")
        print("|---|" + "---|" * len(tags))

    def row(name: str, cells: list[str]):
        print(f"| {name} | " + " | ".join(cells) + " |")

    # ---- 1. nominal ----
    nom = {t: load(d, t, "nominal") for t, _ in tags}
    out["nominal"] = {lab: nom[t] for t, lab in tags}
    head("Nominal (selected dance, deploy graph): success · joint_err rad / local body err mm / single-support ankle err rad")
    row("status", [cell(nom[t], "status") for t, _ in tags])
    row("tracking", [cell(nom[t], "track") for t, _ in tags])
    head("Nominal: horizontal drift vs reference — end norm cm / per-step drift |mean| cm", ("metric",))
    for key, name, nd in [("end_fwd_cm", "end forward cm (frame-0 heading)", 2), ("end_lat_cm", "end lateral cm", 2),
                          ("end_norm_cm", "end norm cm", 2), ("mean_norm_cm", "mean norm cm", 2),
                          ("vel_bias_fwd_cms", "velocity bias forward cm/s (current heading)", 2),
                          ("vel_bias_lat_cms", "velocity bias lateral cm/s", 2),
                          ("per_step_drift_fwd_cm_mean", "per-step forward drift cm (signed mean)", 2),
                          ("per_step_drift_fwd_cm_absmean", "per-step forward drift cm (|mean|)", 2),
                          ("per_step_len_err_cm_absmean", "per-step step-length error cm (|mean|)", 2),
                          ("ref_step_len_cm_mean", "reference step length cm", 2)]:
        row(name, [f(nom[t]["v2"]["drift_robot"].get(key), nd) if nom[t] else "n/a" for t, _ in tags])
    head("Nominal: stance-foot slip (contact-point velocity while loaded)", ("metric",))
    for key, name, nd in [("slip_per_stance_cm_mean", "slip per stance cm (mean L/R)", 2),
                          ("slip_per_stance_cm_p90", "slip per stance cm (p90 L/R)", 2),
                          ("slip_speed_mean_cms", "slip speed cm/s (force-weighted mean L/R)", 1),
                          ("foot_origin_drift_cm_mean", "foot-origin drift per stance cm (mean L/R)", 2)]:
        row(name, [f(slip_mean(nom[t], key), nd) if nom[t] else "n/a" for t, _ in tags])
    row("share of loaded substeps > 10 cm/s % (L/R)", [
        " / ".join(f(nom[t]["v2"]["slip"][s]["slipping_share_pct"], 1) for s in ("left", "right")) if nom[t] else "n/a"
        for t, _ in tags])
    row("50 Hz sole-centre stance speed p50 / p95 cm/s (gait metric W6)", [
        f"{nom[t]['v2']['gait_robot']['slip_interior_p50'] * 100:.1f} / {nom[t]['v2']['gait_robot']['slip_interior_p95'] * 100:.1f}"
        if nom[t] and nom[t]["v2"].get("gait_robot") else "n/a" for t, _ in tags])
    head("Nominal: CoM / CoP on the stance foot in single support (u: 0 = heel, 1 = toe)", ("metric",))
    for key, name, nd in [("com_u_mean", "CoM u mean", 2), ("com_u_p90", "CoM u p90", 2),
                          ("com_ahead_of_toe_pct", "CoM ahead of the toe %", 1), ("com_front_quarter_pct", "CoM on the front quarter %", 1),
                          ("com_toe_margin_cm_mean", "CoM toe margin cm (mean)", 2), ("com_toe_margin_cm_min", "CoM toe margin cm (min)", 2),
                          ("cop_u_mean", "CoP u mean", 2), ("cop_front_quarter_pct", "CoP on the front quarter %", 1),
                          ("per_step_u_over_toe_share_pct", "steps whose max CoM u exceeds the toe %", 1)]:
        row(name, [f(nom[t]["v2"]["com_foot_robot"].get(key), nd) if nom[t] else "n/a" for t, _ in tags])
    row("reference (kinematic) CoM u / ahead of toe %", [
        f"{nom[t]['v2']['com_foot_reference']['com_u_mean']:.2f} / {nom[t]['v2']['com_foot_reference']['com_ahead_of_toe_pct']:.1f}"
        if nom[t] else "n/a" for t, _ in tags][:1] + [""] * (len(tags) - 1))
    head("Nominal: per-phase ankle error rad / ankle torque N·m / wy_std", ("phase",))
    for ph, name in [("single_support", "single support"), ("double_support", "double support"), ("flight", "flight")]:
        cells = []
        for t, _ in tags:
            p = nom[t]["per_phase"][ph] if nom[t] else None
            cells.append("-" if not p or not p.get("valid") else
                         f"{p['ankle_err_ref_mean']:.4f} / {p['ankle_torque_mean']:.2f} / {p['wy_std']:.3f}")
        row(f"{name} (frames)", cells)
    row("whole-clip ankle error rad / torque N·m / wy_std", [
        f"{nom[t]['ankle_err_ref_mean']:.4f} / {nom[t]['ankle_torque_mean']:.2f} / {nom[t]['wy_std_all']:.3f}" if nom[t] else "n/a"
        for t, _ in tags])

    # ---- 2. pitch ----
    head("Pitch zero-offset scan: fell@frame, or joint_err rad (deploy graph, nominal physics otherwise)", ("pitch bias deg",))
    out["pitch"] = {}
    for pv in PITCH:
        ds = {t: load(d, t, f"pitch{pv}") for t, _ in tags}
        out["pitch"][pv] = {lab: ds[t] for t, lab in tags}
        row(pv, ["ok" if ds[t] and ds[t]["success"] else (f"FELL@{ds[t]['fell_at']}" if ds[t] else "n/a") for t, _ in tags])
    head("Pitch zero-offset scan: forward velocity bias cm/s (completed runs)", ("pitch bias deg",))
    for pv in PITCH:
        ds = {t: load(d, t, f"pitch{pv}") for t, _ in tags}
        row(pv, [cell(ds[t], "vbias") if ds[t] else "n/a" for t, _ in tags])
    head("Pitch zero-offset scan: pitch_rel deg / com_x_rel cm (completed runs)", ("pitch bias deg",))
    for pv in PITCH:
        ds = {t: load(d, t, f"pitch{pv}") for t, _ in tags}
        row(pv, [cell(ds[t], "pose") if ds[t] else "n/a" for t, _ in tags])

    # ---- 3. friction ----
    head("Wood-floor friction scan: fell@frame, or joint_err rad", ("friction mu",))
    out["friction"] = {}
    for mu in FRIC:
        ds = {t: load(d, t, f"fric{mu}") for t, _ in tags}
        out["friction"][mu] = {lab: ds[t] for t, lab in tags}
        row(mu, [cell(ds[t], "status") if ds[t] and not ds[t]["success"] else (f"{ds[t]['joint_err_rad']:.4f}" if ds[t] else "n/a")
                 for t, _ in tags])
    head("Wood-floor friction scan: slip per stance cm (L/R mean) / slip speed cm/s", ("friction mu",))
    for mu in FRIC:
        ds = {t: load(d, t, f"fric{mu}") for t, _ in tags}
        row(mu, [cell(ds[t], "slip") if ds[t] else "n/a" for t, _ in tags])

    # ---- 4. backward CoM ----
    head("Backward whole-body CoM shift (com_lean): status, pitch_rel deg / com_x_rel cm of completed runs", ("CoM cm",))
    out["com"] = {}
    for cm in ("0.56", "1.5", "2.6", "3.2"):
        ds = {t: load(d, t, f"com{cm}") for t, _ in tags}
        out["com"][cm] = {lab: ds[t] for t, lab in tags}
        row(cm, [cell(ds[t], "status") + ("" if not ds[t] or not ds[t]["success"] else " " + cell(ds[t], "pose")) for t, _ in tags])

    # ---- 5. robustness probes ----
    head("Robustness probes: fell@frame (real_proxy = noise + delay + dynamics + CoM; noise = training observation noise only)", ("probe",))
    out["probes"] = {}
    for cond, name in [("real_proxy_s0", "real_proxy seed 0"), ("real_proxy_s1", "real_proxy seed 1"), ("noise_s0", "obs noise seed 0"),
                       ("noise_s1", "obs noise seed 1"), ("noise_s2", "obs noise seed 2"),
                       ("reset1e-4_s0", "initial joint perturbation 1e-4 rad, seed 0"), ("reset1e-4_s1", "initial joint perturbation 1e-4 rad, seed 1"),
                       ("reset1e-3_s0", "initial joint perturbation 1e-3 rad, seed 0"), ("reset1e-3_s1", "initial joint perturbation 1e-3 rad, seed 1")]:
        ds = {t: load(d, t, cond) for t, _ in tags}
        out["probes"][cond] = {lab: ds[t] for t, lab in tags}
        row(name, [cell(ds[t], "status") if ds[t] else "n/a" for t, _ in tags])

    # ---- 6. dance1 ----
    head("Previous deploy reference dance1_subject3_255_706 (15 s): status · joint_err / body err mm / SS ankle err", ("test",))
    out["dance1"] = {}
    for cond, name in [("d1_nominal", "nominal"), ("d1_pitch-1.0", "pitch bias -1 deg"), ("d1_pitch-0.5", "pitch bias -0.5 deg"),
                       ("d1_pitch-0.25", "pitch bias -0.25 deg"), ("d1_pitch0.25", "pitch bias +0.25 deg"),
                       ("d1_pitch0.5", "pitch bias +0.5 deg"), ("d1_pitch1.0", "pitch bias +1 deg"),
                       ("d1_fric0.6", "friction 0.6"), ("d1_fric0.4", "friction 0.4"), ("d1_com2.6", "backward CoM 2.6 cm"),
                       ("d1_real_proxy_s0", "real_proxy seed 0")]:
        ds = {t: load(d, t, cond) for t, _ in tags}
        out["dance1"][cond] = {lab: ds[t] for t, lab in tags}
        row(name, [cell(ds[t], "status") + ("" if not ds[t] or not ds[t]["success"] else " " + cell(ds[t], "track")) for t, _ in tags])
    head("dance1 nominal: end drift norm cm / per-step drift |mean| cm · slip per stance cm / speed cm/s", ("metric",))
    ds = {t: load(d, t, "d1_nominal") for t, _ in tags}
    row("dance1 nominal", [cell(ds[t], "drift") + " · " + cell(ds[t], "slip") if ds[t] and ds[t]["success"] else "n/a" for t, _ in tags])

    # ---- 7. deploy check + gates ----
    head("Deploy-graph replay on the kit reference (tools/f1_deploy_check.py) and pre-registered gates A1–A5", ("item",))
    out["deploy_check"] = {}
    for t, lab in tags:
        p = d / f"{t}__deploy_check.json"
        if p.exists():
            out["deploy_check"][lab] = json.loads(p.read_text())
    row("deploy check: frames / joint_err rad / body err mm", [
        f"{out['deploy_check'][lab]['frames_played']}/{out['deploy_check'][lab]['frames_total']} / "
        f"{out['deploy_check'][lab]['joint_err_rad']:.4f} / {out['deploy_check'][lab]['body_err_local_m'] * 1000:.1f}"
        if lab in out["deploy_check"] else "n/a" for _, lab in tags])
    out["acceptance"] = {}
    for t, lab in tags:
        p = d / f"{t}__acceptance" / "acceptance.json"
        if p.exists():
            out["acceptance"][lab] = json.loads(p.read_text())
    row("A1–A5 (4 clips)", ["PASS" if out["acceptance"].get(lab, {}).get("pass") else
                            ("FAIL" if lab in out["acceptance"] else "n/a") for _, lab in tags])
    for clip in ("dance1_subject3_255_706", "dance2_subject1_352_795", "dance2_subject4_2835_2925", "dance2_subject3_300_450"):
        cells = []
        for _, lab in tags:
            acc = out["acceptance"].get(lab)
            c = next((x for x in (acc or {}).get("clips", []) if x["clip"] == clip), None)
            cells.append("n/a" if c is None or "error" in c else
                         f"{'✓' if c['pass'] else '✗'} A2 {c['A2_local_mm']:.1f} A3 {c['A3_joint_rad']:.4f} "
                         f"A4 {c['A4_flat_l']:.1f}/{c['A4_flat_r']:.1f} A5 {c['A5_adduct_pct']:.2f}")
        row(clip, cells)

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
