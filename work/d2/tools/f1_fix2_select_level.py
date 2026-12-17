#!/usr/bin/env python3
"""Eligibility and ranking of the sim2real fix #2 candidate policies from their CPU eval matrices
(scripts/f1_ucloud_eval_fix2.sh, tool v2.1).

Eligibility (all must hold, against the A22 delivery = --base tag) - fixed before the results of the candidates:
  - pre-registered gates A1-A5 PASS (<tag>__acceptance/acceptance.json)
  - nominal joint_err <= base + 0.005 rad; nominal single-support ankle error <= base x 1.10 (tracking guards)
  - nominal and mu = 0.4 slip per stance <= base x 1.10 (no slip regression)
  - every pitch offset (-2..+2 deg, 14 values), 3 observation-noise seeds and 2 real_proxy seeds complete the clip
Amended guard (--no_drift_regression, added 2026-12-11 after F3's result; disclosed in the report): nominal forward
velocity bias and end drift not worse than the base (+0.2 cm/s / +1.0 cm) - a new package must not drift more than the
old one.
Ranking (--rank):
  slip   (rule fixed before the results): slip per stance at mu = 0.4 (0.10 cm bins), then nominal slip, then end drift
  drift  : end drift (1 cm bins), then slip at mu = 0.4
  pitch  : pitch-offset velocity-bias slope (0.25 cm/s/deg bins), then end drift, then slip at mu = 0.4

usage: python tools/f1_fix2_select_level.py --dir <eval dir> --base old --tag <tag> [--tag ...] [--select]
       [--rank off|slip|drift|pitch] [--no_drift_regression]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PITCH = ["-2.0", "-1.0", "-0.5", "-0.25", "-0.1", "-0.05", "-0.02", "0.02", "0.05", "0.1", "0.25", "0.5", "1.0", "2.0"]
NAN = float("nan")


def load(d: Path, tag: str, cond: str) -> dict | None:
    p = d / f"{tag}__{cond}.json"
    return json.loads(p.read_text()) if p.exists() else None


def slip(d: dict | None) -> float:
    if d is None:
        return NAN
    s = d["v2"]["slip"]
    return 0.5 * (s["left"]["slip_per_stance_cm_mean"] + s["right"]["slip_per_stance_cm_mean"])


def vbias(d: dict | None) -> float:
    return d["v2"]["drift_robot"]["vel_bias_fwd_cms"] if d is not None else NAN


def evaluate(d: Path, base: str, tag: str, no_drift_regression: bool) -> dict:
    nom, bn = load(d, tag, "nominal"), load(d, base, "nominal")
    acc_p = d / f"{tag}__acceptance" / "acceptance.json"
    acc = json.loads(acc_p.read_text()) if acc_p.exists() else None
    r = dict(tag=tag, gates=bool(acc and acc.get("pass")), reasons=[], joint_err=NAN, ss_ankle=NAN, slip_nom=NAN,
             slip04=NAN, drift=NAN, vbias_fwd=NAN, lean_gain=NAN, pitch_vbias_slope=NAN)
    if nom is None or bn is None:
        r["reasons"].append("no nominal json")
        r["ok"] = False
        return r
    r["joint_err"] = nom["joint_err_rad"]
    r["ss_ankle"] = nom["per_phase"]["single_support"]["ankle_err_ref_mean"]
    r["slip_nom"] = slip(nom)
    r["slip04"] = slip(load(d, tag, "fric0.4"))
    r["drift"] = nom["v2"]["drift_robot"]["end_norm_cm"]
    r["vbias_fwd"] = vbias(nom)
    pm, pp = load(d, tag, "pitch-2.0"), load(d, tag, "pitch2.0")
    if pm is not None and pp is not None and pm["success"] and pp["success"]:
        r["pitch_vbias_slope"] = abs(vbias(pm) - vbias(pp)) / 4.0  # cm/s per deg of offset
        r["lean_gain"] = -(pm["pitch_rel_mean_deg"] - pp["pitch_rel_mean_deg"]) / 4.0  # deg pitch_rel per deg
    if not r["gates"]:
        r["reasons"].append("A1-A5 FAIL")
    if r["joint_err"] > bn["joint_err_rad"] + 0.005 + 1e-12:
        r["reasons"].append(f"joint_err {r['joint_err']:.4f} > {bn['joint_err_rad'] + 0.005:.4f}")
    ba = bn["per_phase"]["single_support"]["ankle_err_ref_mean"]
    if r["ss_ankle"] > ba * 1.10 + 1e-12:
        r["reasons"].append(f"SS ankle {r['ss_ankle']:.4f} > {ba * 1.10:.4f}")
    if r["slip_nom"] > slip(bn) * 1.10 + 1e-12:
        r["reasons"].append(f"slip {r['slip_nom']:.2f} > {slip(bn) * 1.10:.2f}")
    b04 = slip(load(d, base, "fric0.4"))
    if r["slip04"] > b04 * 1.10 + 1e-12:
        r["reasons"].append(f"slip@0.4 {r['slip04']:.2f} > {b04 * 1.10:.2f}")
    if no_drift_regression:
        if abs(r["vbias_fwd"]) > abs(vbias(bn)) + 0.2 + 1e-12:
            r["reasons"].append(f"forward velocity bias {r['vbias_fwd']:+.2f} vs base {vbias(bn):+.2f} cm/s")
        bd = bn["v2"]["drift_robot"]["end_norm_cm"]
        if r["drift"] > bd + 1.0 + 1e-12:
            r["reasons"].append(f"end drift {r['drift']:.1f} vs base {bd:.1f} cm")
    fell = []
    for c in PITCH:
        x = load(d, tag, f"pitch{c}")
        if x is None or not x["success"]:
            fell.append(f"pitch{c}")
    for c in ("noise_s0", "noise_s1", "noise_s2", "real_proxy_s0", "real_proxy_s1"):
        x = load(d, tag, c)
        if x is None or not x["success"]:
            fell.append(c)
    if fell:
        r["reasons"].append("did not complete: " + ",".join(fell))
    r["ok"] = not r["reasons"]
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base", default="old")
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--rank", default="slip", choices=("off", "slip", "drift", "pitch"))
    ap.add_argument("--no_drift_regression", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    rows = [evaluate(d, a.base, t, a.no_drift_regression) for t in a.tag]
    print("| policy | A1-A5 | joint_err | SS ankle | slip cm (nominal / mu 0.4) | end drift cm | vel bias fwd cm/s | "
          "lean gain deg/deg | pitch vbias slope cm/s/deg | eligible |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['tag']} | {'PASS' if r['gates'] else 'FAIL'} | {r['joint_err']:.4f} | {r['ss_ankle']:.4f} | "
              f"{r['slip_nom']:.2f} / {r['slip04']:.2f} | {r['drift']:.1f} | {r['vbias_fwd']:+.2f} | "
              f"{r['lean_gain']:+.2f} | {r['pitch_vbias_slope']:.2f} | "
              f"{'yes' if r['ok'] else 'no: ' + '; '.join(r['reasons'])} |")
    ok = [r for r in rows if r["ok"]]
    if a.rank == "off" or len(ok) < 2:
        best = ok[0]["tag"] if ok else "NONE"
    elif a.rank == "slip":
        best = min(ok, key=lambda r: (round(r["slip04"] / 0.10), round(r["slip_nom"] / 0.10), r["drift"]))["tag"]
    elif a.rank == "drift":
        best = min(ok, key=lambda r: (round(r["drift"] / 1.0), round(r["slip04"] / 0.10)))["tag"]
    else:
        best = min(ok, key=lambda r: (round(r["pitch_vbias_slope"] / 0.25), round(r["drift"] / 1.0),
                                      round(r["slip04"] / 0.10)))["tag"]
    print(f"SELECT {best}" if a.select else f"BEST {best}")


if __name__ == "__main__":
    main()
