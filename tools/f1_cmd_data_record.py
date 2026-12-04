#!/usr/bin/env python3
"""Write docs/cmd_data_record.md from the library manifests, the rejected list and the generator dataset
(data inventory + gate record of the UMR e4ea1c0 additions). Usage: python tools/f1_cmd_data_record.py"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def main():
    rej = json.loads((REPO / "work/cmd_rejected.json").read_text())
    rows = ["# 数据清单与过门记录（命令条件生成器数据，UMR e4ea1c0）", "",
            "> 2026-12-04。来源 Lee-Weather/UMR `umr_data/F1` @ e4ea1c0（提交说明「发布 F1 训练参考集和重定向轨迹」）。工具链与走跑线相同、阈值不变："
            "`tools/f1_umr_to_pm_npz.py`（qpos→PartyMimic 50 Hz）→ `tools/f1_walkrun_recipe.py`（v7 旗标 `--widen_deg 9 --smooth 11 --pitch_thr_deg 3 "
            "--roll_thr_deg 2 --factor 0.1`，跑组加 `--plant_flight bridge_final`）→ `tools/f1_build_walk_run_library.py`（九门 + 走跑口径，整段或 4 s 滑窗）。"
            "驱动脚本 `tools/f1_cmd_data_build.py`，逐段配方记录 `work/cmd_data_build.json`；本文件由 `tools/f1_cmd_data_record.py` 生成。", "",
            "## 1. 远端 vs 本地差异", "",
            "| 项 | 数值 |", "|---|---|",
            "| 远端 npz（e4ea1c0） | 210 |",
            "| 本地 11-30 版本 | 129（与远端同名文件 129/129 字节数一致，无改动） |",
            "| 新增 | 81（cmu_slow_top25 25、from_g1_walk 29、s2_l 13、stage2_in 14），35.5 MB，已同步到 `data/umr_f1/` |",
            "| 原始覆盖（`docs/umr_f1_inventory.md`） | 210 段 3264 s；站 24% / 慢走 60% / 走 11% / 跑 4%；侧向 23%、倒退 8%、转向 55% |", "",
            "## 2. 入库结果", ""]
    for lib in ("f1_walk_cmd", "f1_run_cmd"):
        m = json.loads((REPO / f"data/motions/{lib}/manifest.json").read_text())
        srcs = collections.OrderedDict()
        for r in m:
            srcs.setdefault(r["source_clip"].split("/")[0], []).append(r)
        rows += [f"### `data/motions/{lib}`：{len(m)} 段 / {sum(r['duration_s'] for r in m):.0f} s", "",
                 "| 来源组 | 段 | 时长 s | v_mean 范围 m/s | 整段过门 | 窗口 | 豁免 |", "|---|---:|---:|---|---:|---:|---:|"]
        for g, rs in srcs.items():
            v = [r["v_mean"] for r in rs]
            rows.append(f"| {g} | {len(rs)} | {sum(r['duration_s'] for r in rs):.0f} | {min(v):.2f}–{max(v):.2f} | "
                        f"{sum(r['whole_clip'] for r in rs)} | {sum(not r['whole_clip'] for r in rs)} | {sum(len(r['waivers']) for r in rs)} |")
        fl = [r["flat_pct"] for r in m]
        rows += ["",
                 f"平贴率（左/右）最小 {min(min(x) for x in fl):.0f}%；双侧内收帧比例最大 {max(r['adduct_pct'] for r in m):.1f}%（门 ≤3%）；"
                 f"双支撑踝距/髋宽比最小 {min(r['ds_ratio_mean'] for r in m):.2f}（门 mean ≥1.15，只在双支撑帧 ≥10 时生效；无双支撑段按走跑口径只判内收，豁免 {sum(any(w.startswith('stance') for w in r['waivers']) for r in m)} 段）；最低穿地 {min(r['ground_min'] for r in m) * 100:.1f} cm（容差 1.5 cm）；"
                 f"最小自碰距离 {min(r['self_min'] for r in m) * 100:.1f} cm（门 ≥0.5 cm）。", ""]
    rows += ["## 3. 未入库（%d 段，`work/cmd_rejected.json`）" % len(rej), "", "| 段 | 原因 |", "|---|---|"]
    rows += [f"| {r['clip']} | {r['reason']} |" for r in rej]
    rows += ["", "说明：速度超包络 = 跑段 v_mean > 2.4 或 v_p95 > 2.7 m/s（F1 包络，≥3.0 不可行）；flatness = 支撑期脚掌平贴率 < 90%；"
             "vel = 关节速度超限；stance = 站距/内收；arm = 手臂饱和/腕 ROM。**没有放松任何物理可行性门（穿地 / 自碰 / 关节限位 / 速度）**；"
             "只沿用走跑口径（无双支撑只判内收；源钉死腕豁免）。", "",
             "## 4. 生成器训练集（`tools/f1_cmd_dataset.py`，`work/locogen/dataset_v1.json`）", "",
             "库 = f1_walk（71 段 385 s）+ f1_walk_cmd（133 段 2013 s）+ f1_run_e1g（39 段 161 s）+ f1_run_cmd（13 段 56 s），左右镜像"
             "（镜像规则由 MJCF 关节轴推导、FK 逐刚体核对误差 0）。逐帧标签：相位（左脚触地 0 / 右脚 0.5）、步频、命令 = 1 s 平滑的偏航系根速度 (vx, vy, ω)、"
             "模式（走/跑/站立）。", "",
             "| 模式 | 帧数 | 时长 s | 速度 p5/50/95 m/s | 步频 p5/50/95 步/s |", "|---|---:|---:|---|---|"]
    d = np.load(REPO / "work/locogen/dataset_v1.npz")
    sp = np.hypot(d["cmd"][:, 0], d["cmd"][:, 1])
    for i, name in enumerate(("walk", "run", "stand")):
        sel = d["mode"] == i
        h = d["step_hz"][sel]
        h = h[np.isfinite(h) & (h > 0)]
        rows.append(f"| {name} | {sel.sum()} | {sel.sum() / 50:.0f} | {np.percentile(sp[sel], 5):.2f}/{np.percentile(sp[sel], 50):.2f}/{np.percentile(sp[sel], 95):.2f} | "
                    + (f"{np.percentile(h, 5):.2f}/{np.percentile(h, 50):.2f}/{np.percentile(h, 95):.2f} |" if len(h) else "— |"))
    h, e = np.histogram(sp[d["mode"] == 0], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0])
    rows += ["", "行走速度分布（秒）：" + ", ".join(f"{a:.1f}–{b:.1f}: {x / 50:.0f}" for a, b, x in zip(e[:-1], e[1:], h)), ""]
    (REPO / "docs/cmd_data_record.md").write_text("\n".join(rows) + "\n")
    print("wrote docs/cmd_data_record.md", len(rows), "lines")


if __name__ == "__main__":
    main()
