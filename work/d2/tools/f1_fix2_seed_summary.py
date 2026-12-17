#!/usr/bin/env python3
"""Seed summary of the fix-#2 arms under the rule pre-registered in docs/sim2sim_report_fix2.md section 9.9.1
(written on 2026-12-12 00:45 UTC, before any result of queue C).

Per configuration (a list of training seeds) it reports, without dropping failed seeds:
  * the A1-A5 pass count over the seeds and the held-out foot-flatness pair of every seed;
  * the median and the range (max - min) of the headline replay metrics.
Difference test against the baseline configuration: the two configurations "differ" on a metric only if the
difference of their medians is larger than the larger of the two seed ranges.

usage:
  python tools/f1_fix2_seed_summary.py --dir eval/x \
      --base "old config=f1_dance_dr_v1_a50_s0_ucloud,f1_dance_dr_v1_a50_s1_ucloud,f1_dance_dr_v1_a50_s2_ucloud" \
      --config "D=f1_dance_drlite_a50_s0_ucloud,f1_dance_drlite_a50_s1_ucloud,f1_dance_drlite_a50_s2_ucloud" \
      [--json out.md]
The JSON files are those of scripts/f1_ucloud_eval_fix2.sh (tools/f1_sim2real_metrics.py v2.1 + tools/f1_acceptance.py).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HELDOUT = "dance2_subject3_300_450"


def slip(d: dict, key: str = "slip_per_stance_cm_mean") -> float:
    return 0.5 * (d["v2"]["slip"]["left"][key] + d["v2"]["slip"]["right"][key])

# (key, label, decimals, conditions, getter)
METRICS = [
    ("joint_err", "joint_err rad", 4, ("nominal",), lambda c: c["nominal"]["joint_err_rad"]),
    ("body_mm", "local body err mm", 1, ("nominal",), lambda c: c["nominal"]["body_err_local_m"] * 1000),
    ("ss_ankle", "single-support ankle err rad", 4, ("nominal",), lambda c: c["nominal"]["per_phase"]["single_support"]["ankle_err_ref_mean"]),
    ("end_cm", "end drift cm", 2, ("nominal",), lambda c: c["nominal"]["v2"]["drift_robot"]["end_norm_cm"]),
    ("vb", "forward velocity bias cm/s", 2, ("nominal",), lambda c: c["nominal"]["v2"]["drift_robot"]["vel_bias_fwd_cms"]),
    ("slip", "slip cm/stance, nominal", 2, ("nominal",), lambda c: slip(c["nominal"])),
    ("slip04", "slip cm/stance, mu 0.4", 2, ("fric0.4",), lambda c: slip(c["fric0.4"])),
    ("sspeed", "slip speed cm/s, nominal", 1, ("nominal",), lambda c: slip(c["nominal"], "slip_speed_mean_cms")),
    ("lean", "lean gain deg/deg", 2, ("pitch-2.0", "pitch2.0"), lambda c: (c["pitch2.0"]["pitch_rel_mean_deg"] - c["pitch-2.0"]["pitch_rel_mean_deg"]) / 4),
    ("slope", "pitch-offset drift slope cm/s/deg", 2, ("pitch-2.0", "pitch2.0"),
     lambda c: abs(c["pitch2.0"]["v2"]["drift_robot"]["vel_bias_fwd_cms"] - c["pitch-2.0"]["v2"]["drift_robot"]["vel_bias_fwd_cms"]) / 4),
    ("d1_end", "dance1 end drift cm", 2, ("d1_nominal",), lambda c: c["d1_nominal"]["v2"]["drift_robot"]["end_norm_cm"]),
    ("d1_slip", "dance1 slip cm/stance", 2, ("d1_nominal",), lambda c: slip(c["d1_nominal"])),
]


def seed_values(d: Path, tag: str) -> dict:
    conds = sorted({c for m in METRICS for c in m[3]})
    c = dict()
    for cond in conds:
        p = d / f"{tag}__{cond}.json"
        if p.exists():
            j = json.loads(p.read_text())
            if j.get("success"):
                c[cond] = j
    out = dict()
    for key, _, _, _, get in METRICS:
        try:
            v = get(c)
        except (KeyError, TypeError):
            v = float("nan")
        out[key] = float(v)
    acc = d / f"{tag}__acceptance" / "acceptance.json"
    if acc.exists():
        a = json.loads(acc.read_text())
        h = next((x for x in a.get("clips", []) if x.get("clip") == HELDOUT), dict())
        out["gate"] = 1 if a.get("pass") else 0
        out["heldout"] = (h.get("A4_flat_l", float("nan")), h.get("A4_flat_r", float("nan")))
    else:
        out["gate"] = float("nan")
        out["heldout"] = (float("nan"), float("nan"))
    return out


def med_rng(vals: list) -> tuple:
    v = [x for x in vals if x == x]
    if not v:
        return float("nan"), float("nan")
    return statistics.median(v), max(v) - min(v)


def parse(arg: str):
    name, _, tags = arg.partition("=")
    return name, [t for t in tags.split(",") if t]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base", required=True, help='"name=tag,tag,tag"')
    ap.add_argument("--config", action="append", default=[], help='"name=tag,tag,tag" (repeatable)')
    ap.add_argument("--json", default=None)
    ap.add_argument("--min_seeds_test", type=int, default=3,
                    help="configurations with fewer seeds are listed but not put through the difference test")
    a = ap.parse_args(argv[1:])
    d = Path(a.dir)
    configs = [parse(a.base)] + [parse(x) for x in a.config]
    rows = dict()
    lines = []
    for name, tags in configs:
        rows[name] = [seed_values(d, t) for t in tags]
    base_name, base_tags = configs[0]

    lines.append(f"Seeds per configuration (selected dance, CPU MuJoCo deploy graph, tool v2.1); baseline = {base_name}. "
                 f"Median (range = max - min); failed seeds are kept.")
    lines.append("")
    lines.append("| configuration | seeds | A1-A5 pass | held-out foot-flatness L/R per seed | " + " | ".join(m[1] for m in METRICS) + " |")
    lines.append("|---|---|---|---|" + "---|" * len(METRICS))
    for name, tags in configs:
        rs = rows[name]
        gates = [r["gate"] for r in rs]
        g = sum(gates) if all(x == x for x in gates) else float("nan")
        ho = "; ".join("%.1f/%.1f" % r["heldout"] for r in rs)
        cells = []
        for key, _, nd, _, _ in METRICS:
            m, rg = med_rng([r[key] for r in rs])
            cells.append(("%." + str(nd) + "f (%." + str(nd) + "f)") % (m, rg))
        lines.append(f"| {name} | {len(tags)} | {g:g}/{len(tags)} | {ho} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"Difference test vs {base_name} (pre-registered): a configuration differs on a metric only if "
                 "|median difference| > the larger of the two seed ranges.")
    lines.append("")
    lines.append("| configuration | metric | baseline median (range) | config median (range) | median difference | larger range | verdict |")
    lines.append("|---|---|---|---|---|---|---|")
    diff_count = dict()
    for name, tags in configs[1:]:
        if len(tags) < a.min_seeds_test:
            lines.append(f"| {name} | (only {len(tags)} seed(s): listed above, not tested) | | | | | not tested |")
            continue
        for key, label, nd, _, _ in METRICS:
            bm, br = med_rng([r[key] for r in rows[base_name]])
            cm, cr = med_rng([r[key] for r in rows[name]])
            if not (bm == bm and cm == cm):
                continue
            delta = cm - bm
            larger = max(br, cr)
            verdict = "DIFFERENT" if abs(delta) > larger else "no distinguishable difference"
            if verdict == "DIFFERENT":
                diff_count[name] = diff_count.get(name, 0) + 1
            lines.append(f"| {name} | {label} | %.{nd}f (%.{nd}f) | %.{nd}f (%.{nd}f) | %+.{nd}f | %.{nd}f | {verdict} |" % (bm, br, cm, cr, delta, larger))
    lines.append("")
    for name in diff_count:
        lines.append(f"- {name}: {diff_count[name]} of {len(METRICS)} metrics differ from {base_name} beyond the seed ranges.")
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(configs=dict(configs), seeds=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
