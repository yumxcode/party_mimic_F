#!/usr/bin/env python3
"""Print the v2 metrics of tools/f1_sim2real_metrics.py JSON files side by side (markdown-ready lines).

usage: python tools/f1_s2r_compare.py <json> [<json> ...]      (or a directory: every *.json in it)
       python tools/f1_s2r_compare.py --compare <new.json> <a22.json>   (v1 regression: old keys must be equal)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

V1_KEYS = ["frames_played", "success", "fell_at", "joint_err_rad", "body_err_local_m", "root_err_m", "min_base_z",
           "ankle_err_ref_mean", "ankle_torque_mean", "wy_std_all", "pitch_rel_mean_deg", "com_x_rel_mean_m"]


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def row(name: str, get, files: list[Path]) -> str:
    vals = []
    for f in files:
        d = load(f)
        try:
            v = get(d)
        except Exception:
            v = None
        vals.append("-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
    return f"| {name} | " + " | ".join(vals) + " |"


def table(files: list[Path]) -> None:
    heads = [f.stem for f in files]
    print("| metric | " + " | ".join(heads) + " |")
    print("|---|" + "---|" * len(files))
    sp = lambda d, ph, k: d["per_phase"][ph].get(k)  # noqa: E731
    s2 = lambda d, s, k: d["v2"]["slip"][s].get(k)  # noqa: E731
    cf = lambda d, k: d["v2"]["com_foot_robot"].get(k)  # noqa: E731
    dr = lambda d, k: d["v2"]["drift_robot"].get(k)  # noqa: E731
    gr = lambda d, k: (d["v2"].get("gait_robot") or {}).get(k)  # noqa: E731
    gref = lambda d, k: (d["v2"].get("gait_reference") or {}).get(k)  # noqa: E731
    for name, get in [
        ("success", lambda d: d["success"]), ("fell_at", lambda d: d["fell_at"]), ("frames", lambda d: d["frames_played"]),
        ("joint_err rad", lambda d: d["joint_err_rad"]), ("body_err_local mm", lambda d: d["body_err_local_m"] * 1000),
        ("ankle_err rad", lambda d: d["ankle_err_ref_mean"]), ("ankle_tau Nm", lambda d: d["ankle_torque_mean"]),
        ("wy_std_all", lambda d: d["wy_std_all"]), ("pitch_rel deg", lambda d: d["pitch_rel_mean_deg"]),
        ("com_x_rel cm", lambda d: d["com_x_rel_mean_m"] * 100),
        ("SS ankle_err", lambda d: sp(d, "single_support", "ankle_err_ref_mean")),
        ("SS ankle_tau", lambda d: sp(d, "single_support", "ankle_torque_mean")),
        ("SS pitch_rel", lambda d: sp(d, "single_support", "pitch_rel_mean_deg")),
        ("SS com_x_rel cm", lambda d: sp(d, "single_support", "com_x_rel_mean_m") * 100),
        ("DS ankle_err", lambda d: sp(d, "double_support", "ankle_err_ref_mean")),
        ("DS wy_std", lambda d: sp(d, "double_support", "wy_std")),
        ("FL ankle_err", lambda d: sp(d, "flight", "ankle_err_ref_mean")),
        ("SS frames", lambda d: sp(d, "single_support", "frames")), ("DS frames", lambda d: sp(d, "double_support", "frames")),
        ("FL frames", lambda d: sp(d, "flight", "frames")),
        ("drift end fwd cm", lambda d: dr(d, "end_fwd_cm")), ("drift end lat cm", lambda d: dr(d, "end_lat_cm")),
        ("drift max|fwd| cm", lambda d: dr(d, "max_abs_fwd_cm")), ("drift mean norm cm", lambda d: dr(d, "mean_norm_cm")),
        ("drift @half fwd cm", lambda d: dr(d, "at_half_fwd_cm")),
        ("vel bias fwd cm/s", lambda d: dr(d, "vel_bias_fwd_cms")), ("vel bias lat cm/s", lambda d: dr(d, "vel_bias_lat_cms")),
        ("per-step drift fwd cm (mean)", lambda d: dr(d, "per_step_drift_fwd_cm_mean")),
        ("per-step drift fwd cm (|mean|)", lambda d: dr(d, "per_step_drift_fwd_cm_absmean")),
        ("per-step len err cm (|mean|)", lambda d: dr(d, "per_step_len_err_cm_absmean")),
        ("ref steps", lambda d: dr(d, "ref_steps")), ("ref step len cm", lambda d: dr(d, "ref_step_len_cm_mean")),
        ("L slip speed cm/s", lambda d: s2(d, "left", "slip_speed_mean_cms")),
        ("R slip speed cm/s", lambda d: s2(d, "right", "slip_speed_mean_cms")),
        ("L slip/stance cm", lambda d: s2(d, "left", "slip_per_stance_cm_mean")),
        ("R slip/stance cm", lambda d: s2(d, "right", "slip_per_stance_cm_mean")),
        ("L slip/stance p90 cm", lambda d: s2(d, "left", "slip_per_stance_cm_p90")),
        ("R slip/stance p90 cm", lambda d: s2(d, "right", "slip_per_stance_cm_p90")),
        ("L foot-origin drift cm", lambda d: s2(d, "left", "foot_origin_drift_cm_mean")),
        ("R foot-origin drift cm", lambda d: s2(d, "right", "foot_origin_drift_cm_mean")),
        ("L slipping >10cm/s %", lambda d: s2(d, "left", "slipping_share_pct")),
        ("R slipping >10cm/s %", lambda d: s2(d, "right", "slipping_share_pct")),
        ("gait slip p50 cm/s", lambda d: gr(d, "slip_interior_p50") and gr(d, "slip_interior_p50") * 100),
        ("gait slip p95 cm/s", lambda d: gr(d, "slip_interior_p95") and gr(d, "slip_interior_p95") * 100),
        ("gait mid-stance drift p50 cm", lambda d: gr(d, "slip_mid_drift_cm_p50")),
        ("gait mid-stance drift p90 cm", lambda d: gr(d, "slip_mid_drift_cm_p90")),
        ("gait swing apex cm", lambda d: gr(d, "swing_apex_median_m") and gr(d, "swing_apex_median_m") * 100),
        ("gait cadence /s", lambda d: gr(d, "cadence_steps_per_s")), ("gait flight %", lambda d: gr(d, "flight_pct")),
        ("gait DS %", lambda d: gr(d, "double_support_pct")),
        ("REF gait slip p50 cm/s", lambda d: gref(d, "slip_interior_p50") and gref(d, "slip_interior_p50") * 100),
        ("REF gait swing apex cm", lambda d: gref(d, "swing_apex_median_m") and gref(d, "swing_apex_median_m") * 100),
        ("REF gait slip/stance p50 cm", lambda d: gref(d, "slip_drift_cm_p50")),
        ("SS CoM u (0=heel,1=toe)", lambda d: cf(d, "com_u_mean")), ("SS CoM u p90", lambda d: cf(d, "com_u_p90")),
        ("SS CoM ahead of toe %", lambda d: cf(d, "com_ahead_of_toe_pct")),
        ("SS CoM front quarter %", lambda d: cf(d, "com_front_quarter_pct")),
        ("SS CoM toe margin cm", lambda d: cf(d, "com_toe_margin_cm_mean")),
        ("SS CoM toe margin min cm", lambda d: cf(d, "com_toe_margin_cm_min")),
        ("SS CoM lat cm", lambda d: cf(d, "com_lat_cm_mean")),
        ("SS CoP u", lambda d: cf(d, "cop_u_mean")), ("SS CoP front quarter %", lambda d: cf(d, "cop_front_quarter_pct")),
        ("SS per-step u_max", lambda d: cf(d, "per_step_u_max_mean")),
        ("SS steps with CoM>toe %", lambda d: cf(d, "per_step_u_over_toe_share_pct")),
        ("REF SS CoM u", lambda d: d["v2"]["com_foot_reference"].get("com_u_mean")),
        ("REF SS CoM ahead of toe %", lambda d: d["v2"]["com_foot_reference"].get("com_ahead_of_toe_pct")),
        ("REF SS CoM front quarter %", lambda d: d["v2"]["com_foot_reference"].get("com_front_quarter_pct")),
        ("REF SS CoM toe margin cm", lambda d: d["v2"]["com_foot_reference"].get("com_toe_margin_cm_mean")),
        ("REF SS CoM lat cm", lambda d: d["v2"]["com_foot_reference"].get("com_lat_cm_mean")),
    ]:
        print(row(name, get, files))


def compare(new: Path, old: Path) -> None:
    a, b = load(new), load(old)
    bad = 0
    for k in V1_KEYS:
        same = a.get(k) == b.get(k)
        bad += not same
        print(f"{'OK  ' if same else 'DIFF'} {k}: {b.get(k)} -> {a.get(k)}")
    for ph in ("flight", "double_support", "single_support"):
        o, n = b["per_phase"][ph], a["per_phase"][ph]
        d = [k for k in o if o[k] != n.get(k)]
        bad += bool(d)
        print(("OK   " if not d else "DIFF ") + f"per_phase[{ph}] diffs: {d}")
    print("REGRESSION", "PASS" if not bad else f"FAIL ({bad})")


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--compare":
        compare(Path(args[1]), Path(args[2]))
        return
    files = []
    for a in args:
        p = Path(a)
        files += sorted(p.glob("*.json")) if p.is_dir() else [p]
    table(files)


if __name__ == "__main__":
    main()
