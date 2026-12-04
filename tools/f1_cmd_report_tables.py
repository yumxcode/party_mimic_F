#!/usr/bin/env python3
"""Markdown tables for docs/sim2sim_report_cmd.md from eval/<tag>/cmd*/acceptance_cmd.json (+ skate json).

    python tools/f1_cmd_report_tables.py --acceptance eval/<tag>/cmd/acceptance_cmd.json [--compare eval/other/acceptance_cmd.json ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(v, nd=3):
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, list):
        return "/".join(fmt(x, nd) for x in v)
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acceptance", nargs="+", required=True)
    ap.add_argument("--names", default="", help="comma labels for the acceptance files (default: dir names)")
    a = ap.parse_args()
    names = a.names.split(",") if a.names else [Path(p).parent.parent.name + ("/" + Path(p).parent.name if Path(p).parent.name.startswith("cmd") else "") for p in a.acceptance]
    accs = [json.loads(Path(p).read_text()) for p in a.acceptance]
    print("## 门表（" + " vs ".join(names) + "）\n")
    print("| 门 | 项 | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    keys = []
    for acc in accs:
        for g in acc["gates"]:
            k = (g["gate"], g["item"])
            if k not in keys:
                keys.append(k)
    for k in keys:
        cells = []
        for acc in accs:
            g = next((x for x in acc["gates"] if (x["gate"], x["item"]) == k), None)
            if g is None:
                cells.append("—")
                continue
            val = fmt(g["value"])
            if g["gate"] == "V1" and "skate" in g.get("note", ""):
                sk = g["note"].split(",")[0].replace("skate ", "")
                try:
                    val += f" (脚滑 {float(sk):.2f} m/s)"
                except ValueError:
                    val += f" (脚滑 {sk})"
            cells.append(f"{'✓' if g['pass'] else '✗'} {val}")
        print(f"| {k[0]} | {k[1].replace('|', '/').replace('mean (always ~0: the root is imposed) + reference stance-foot skate', 'mean + 参考支撑脚滑动')[:80]} | " + " | ".join(cells) + " |")
    for acc, name in zip(accs, names):
        npass = sum(g["pass"] for g in acc["gates"])
        print(f"\n{name}: {npass}/{len(acc['gates'])} 项通过")
    # segments: robot vs cmd per timeline
    print("\n## 各段机器人速度（m/s，偏航系，0.5 s 平滑，段首 1 s 不计）\n")
    print("| 时间线 | 段 | 命令 | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    first = accs[0]["results"]
    for tl, res in first.items():
        segs = [s for s in res.get("segments", []) if "cmd_mean" in s]
        for s in segs:
            cells = []
            for acc in accs:
                r = acc["results"].get(tl, {})
                ss = next((x for x in r.get("segments", []) if x["label"] == s["label"]), None)
                cells.append(fmt(ss["robot_vel_mean"], 2) if ss and "robot_vel_mean" in ss else ("跌倒" if not r.get("success") else "—"))
            print(f"| {tl} | {s['label']} | {fmt(s['cmd_mean'], 2)} | " + " | ".join(cells) + " |")
    print("\n## 切换（play / release）\n")
    print("| 时间线 | 事件 | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for tl in ("dance", "switching"):
        sw0 = first.get(tl, {}).get("switches", [])
        for i, s in enumerate(sw0):
            cells = []
            for acc in accs:
                sw = acc["results"].get(tl, {}).get("switches", [])
                if i < len(sw):
                    x = sw[i]
                    cells.append(f"{x['event']} {x.get('clip') or ''} settle {x.get('settle_time_s')} s, max|Δq| {x['joint_err_max_rad']:.2f}, tilt {x['max_tilt_rad']:.2f}" + (" **跌倒**" if x.get("fell") else ""))
                else:
                    cells.append("—")
            print(f"| {tl} | t={s['t']:.1f}s | " + " | ".join(cells) + " |")
    print("\n## 延迟（ms/帧，CPU）\n")
    print("| 项 | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for k, lab in (("generator_stream", "生成器 + 参考流"), ("policy_onnx", "跟踪器 ONNX"), ("loop_total", "闭环含 MuJoCo")):
        cells = [fmt(max(r.get("latency_ms_per_frame", {}).get(k, 0) for r in acc["results"].values()), 2) for acc in accs]
        print(f"| {lab} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
