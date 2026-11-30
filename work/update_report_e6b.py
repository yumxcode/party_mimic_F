#!/usr/bin/env python3
"""Write the §0.1 / §9.9 updates of docs/sim2sim_report_walk_run.md after E6b (run from the repo root)."""
import json
from pathlib import Path

R = Path(".")


def dance_table():
    rows = []
    for tag, p in (("f1_dance_v6b_s0（舞蹈专用）", "eval/f1_dance_v6b_s0/acceptance/acceptance.json"),
                   ("f1_all_e6b_s0 last.pt（E6b）", "eval/f1_all_e6b_s0/acceptance_dance/acceptance.json")):
        d = json.load(open(p))
        for r in d["clips"]:
            rows.append(f"| `{r['clip']}` | {'训练' if r['kind'] == 'trained' else '留出'} | {tag} | {r['frames_played']}/{r['frames_total']} | "
                        f"{r['A2_local_mm']:.1f} | {r['A3_joint_rad']:.4f} | {r['A4_flat_l']:.1f}/{r['A4_flat_r']:.1f} | {r['A5_adduct_pct']:.2f} | {'✓' if r['pass'] else '✗'} |")
    return ("| 片段 | 类型 | 策略 | 帧 | A2 mm (≤50/80) | A3 rad (≤0.2) | A4 平贴 % L/R (≥90) | A5 内收 % (≤3) | 通过 |\n|---|---|---|---:|---:|---:|---|---:|---|\n"
            + "\n".join(rows) + "\n\n**E6b last.pt：A1–A5 4/4 通过，无退化（A2 9.3/9.5/9.2/30.6 mm）。**\n")


def main():
    p = R / "docs/sim2sim_report_walk_run.md"
    s = p.read_text()
    walk = (R / "work/report_e6b_walk.md").read_text()
    run = (R / "work/report_e6b_run.md").read_text()
    dance = dance_table()
    a = s.index("单变量修复（`--plant_flight bridge`，§9.3）后重训的合一跟踪器")
    b = s.index("## 1. 数据")
    new = """数据门复核（§9.8）之后，跑参考基线改为 **e1b**（`--plant_flight bridge_final`，最终库 99/104 个飞行弧弹道，修订 v3），并以 e1b + GMR 补源重训合一跟踪器。三代合一候选并列（阈值未改）：

| 合一候选 | 跑库 | 任务 | 舞蹈 A1–A5 | 行走 W1–W9 | 跑步 R1–R9（腾空 % 训练段） | 判定对象 |
|---|---|---|---|---|---|---|
| `f1_all_s0` | v7（弧不自洽） | TASK_20261130_129 | 4/4 | 2/6 | 0/6（0–3.8，R9 0/4） | 训练侧选中 ckpt 8000 |
| `f1_all_e6_s0`（历史） | E1 bridge（最终库 61/139 自洽） | TASK_20261130_295 | 4/4 | 1/6 | 0/6（7.0–7.4，R9 2/4） | 训练侧选中 12k（TASK_338） |
| **`f1_all_e6b_s0`**（数据门通过后的候选） | **e1g = e1b + 6 段 GMR LAFAN1 run（39 段/161 s）** | **TASK_20261130_339** | **4/4**（A2 9.3/9.5/9.2/30.6） | **2/6**（B3 94/99、B5 ✓；B10 W4 89.6、LAFAN W4 84、留出慢走 W6/W7、留出转向 W4/W6） | **0/6**（腾空 1.4/3.9/0/3.3，R9 1/4；R4 59–89、R6 14–48 cm） | 训练侧 checkpoint 选择 TASK_20261201_004（§9.9） |

**结论不变：舞蹈达标且三代均无退化；行走部分达标（2/6）；跑步未达标（0/6）。** 跑步腾空相已由数据侧归因并修复参考（E3b 跑专用：R9 2/4），但合一策略上腾空比例在 1–7% 之间随训练波动，R4 落脚平贴与 R6 滑移未动。"最终交付"以 `f1_all_e6b_s0`（数据门通过且补源的管线）为准，其余两代保留为对照；走/跑门的剩余缺口见 §9.9。

"""
    s = s[:a] + new + s[b:]
    if "### 9.9" not in s:
        s = s.rstrip("\n") + """

### 9.9 数据门通过后的训练：E3b、GMR 补源、E6b（2026-12-01）

| 实验 | 任务 | 结果（CPU MuJoCo，last.pt；训练均干净无锁死） |
|---|---|---|
| **E3b** 跑专用，e1b 库（对照 121/181） | TASK_20261130_320 | 腾空 2.7/4.5/2.1/5.6%，**R9 2/4 训练段**（v7 对照 0/4）；R4 50–88%、R6 29–51 cm 不变 → 0/6。归因完成：**R9 = 数据（参考弹道弧），R4/R6 = 该配方/数据下的跟踪极限** |
| **GMR 补源**（契约备选；UMR 需 SMPL-X 输入，本机剩余源为 LAFAN1 BVH） | 本机 | 4 段 LAFAN1 run（238–245 s/段，v_mean 1.1–1.4 m/s）→ 15 s 切片（v ∈ [1.1, 2.2]，p95 ≤ 2.75）→ 同配方 bridge_final → 九门：**24 段中 6 段/46 s 过门**（其余因门 7 平贴、门 8 手臂、门 9 站距、门 4 速度被拒），弹道弧 10/11。并入 e1b → **`data/motions/f1_run_e1g` 39 段/161 s，旅行跑 137 s（≥ 预算 120 s）**，飞行 18.0 s（11.2%），弧 113/119 自洽 |
| **E6b** 合一：走 v7 70 + 跑 e1g 39 + 舞 49（对照 295） | TASK_20261130_339 | 舞蹈 **4/4**；走 **2/6**（B3 94/99 ✓、B5 ✓；B10 W4 89.6、LAFAN W4 84.4、留出慢走 W6/W7 滑移 23.9、留出转向 W4 89.4 + W6 14.6）；跑 **0/6**（腾空 1.4/3.9/0/3.3%，R9 仅 M2_C13；R4 59–89%；R6 48/33 cm） |
| E6 checkpoint 选择（修订 v2） | TASK_20261130_338 | 原生帧加权回报 2k 0.9247 → 12k 0.9300 单调，选中 12k = last.pt（判定不变） |
| E6b checkpoint 选择（修订 v2） | TASK_20261201_004 | （待填） |

E6b 明细：

**舞蹈 A1–A5（v6 参考）**

""" + dance + """
**行走 W1–W9（v7 参考）**

""" + walk + """
**跑步 R1–R9（e1b 参考）**

""" + run + """
剩余缺口的归因（本阶段）：腾空相是否出现由参考弹道弧决定（E3/E3b/E6/E6b 均出现，v7 从不出现），但合一策略上腾空比例随训练在 1–7% 波动、留出段 0%；R4（落脚平贴）与 R6（转向/倒退跑滑移）在 v7/E1/e1b/e1g 四种参考下不变，走侧 W4/W6/W7 在 v7/去 plant/E6b 下不变——这些是该配方（平脚掌压平 + 外展 9° + 根接地）与 ~160 s 跑 / 380 s 走数据下的跟踪精度极限，继续改进需要新的数据口径（如保留足跟-足尖滚动的重定向）或训练侧改动，超出本任务已验证的单变量范围。
"""
    p.write_text(s)
    print("report updated; placeholders left:", s.count("（待填）"))


if __name__ == "__main__":
    main()
