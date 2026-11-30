#!/usr/bin/env python3
"""Report §10 (user decision B: roll-preserving recipe + rev v4 flatness口径) and README/PROGRESS updates."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent


def table(path, label):
    d = json.load(open(path))
    out = [f"| 片段 | 类型 | 跌倒 | body mm | 承载期平贴 % L/R (≥90) | 滚动比 (pol/ref, [0.5,1.5]) | 滑移 p50/p95 cm（参考） | 步频 pol/ref | 速度 pol/ref | 腾空 % pol/ref | 未过 |",
           "|---|---|---|---:|---|---|---|---|---|---|---|"]
    for r in d["clips"]:
        if "error" in r:
            continue
        failed = [k for k, v in r["gates"].items() if not v]
        rr = r.get("roll_ratio")
        ex = r.get("roll_excursion_deg") or [None, None]
        out.append(f"| `{r['clip']}` | {'训练' if r['kind'] == 'trained' else '留出'} | {r['fell_at'] if r['fell_at'] is not None else '否'} | {r['body_err_mm']:.1f} | "
                   f"{r['flat_pct'][0]:.1f}/{r['flat_pct'][1]:.1f} | {('%.2f (%.1f°/%.1f°)' % (rr, ex[0] or 0, ex[1] or 0)) if rr is not None else '—'} | "
                   f"{r['slip_mid_drift_cm'][0]:.1f}/{r['slip_mid_drift_cm'][1]:.1f}（{r['slip_ref_mid_drift_cm'][0]:.1f}/{r['slip_ref_mid_drift_cm'][1]:.1f}） | "
                   f"{r['cadence'][0]:.2f}/{r['cadence'][1]:.2f} | {r['speed_mps'][0]:.2f}/{r['speed_mps'][1]:.2f} | {r['flight_pct'][0]:.1f}/{r['flight_pct'][1]:.1f} | {', '.join(failed) or '— ✓'} |")
    n = sum(1 for r in d["clips"] if r["pass"])
    out.append(f"\n**{label}：{n}/{len(d['clips'])} 通过。**\n")
    return "\n".join(out)


def main():
    p = R / "docs/sim2sim_report_walk_run.md"
    s = p.read_text()
    e6b_run = table(R / "eval/f1_all_e6b_s0/ckpt8k/acceptance_run_v4/acceptance.json", "f1_all_e6b_s0 ckpt 8000，修订 v4 口径，跑 R1–R9，参考 e1b（历史候选，压平参考）")
    e6b_walk = table(R / "eval/f1_all_e6b_s0/ckpt8k/acceptance_walk_v4/acceptance.json", "f1_all_e6b_s0 ckpt 8000，修订 v4 口径，走 W1–W9，参考 v7（历史候选，压平参考）")
    all_run = table(R / "eval/f1_all_s0/ckpt8k/acceptance_run_v4/acceptance.json", "f1_all_s0 ckpt 8000，修订 v4 口径，跑 R1–R9，参考 v7")
    all_walk = table(R / "eval/f1_all_s0/ckpt8k/acceptance_walk_v4/acceptance.json", "f1_all_s0 ckpt 8000，修订 v4 口径，走 W1–W9，参考 v7")
    run_only = table(R / "eval/f1_run_e1b_s0/acceptance_v4/acceptance.json", "跑专用 f1_run_e1b_s0（TASK_320），修订 v4 口径，参考 e1b")
    sec = """

## 10. 用户决定 B 之后：保留滚动的配方与修订 v4 口径（2026-12-01）

用户决定（原话）："2，跑步不需要那么平贴，本身是需要滚动的。数据和验收门都可以改" → 授权改变数据配方方向（保留足跟-足尖滚动，同步调整门 7 的平贴要求）并扩充跑步源；R4/W4 按"走/跑本身需要滚动"重定口径。

### 10.1 口径校准与定稿（训练前，`work/flatness_calib.json`）

| 参考类型 | 承载期平贴率（去首 15%/尾 25%，15°/10°） | 滚动极差（支撑段 sole pitch 极差中位） |
|---|---:|---:|
| 未压平原始重定向（UMR 129 段转换 / GMR） | 走 70% / 跑 67%（≥90% 的段仅 11% / 3%）：滚动相侵吞承载相，脚尖朝下 8–10° | 走 64° / 跑 36° |
| v7/e1b 压平配方（3°/2° ×0.1，压摆动沿） | 100% / 100% | 走 6.6° / 跑 8.3° |
| **有界滚动 roll10**（10°/8° ×0.3，只压支撑期） | **100% / 100%**（≥90% 的段 99% / 97%） | **走 22° / 跑 10°** |

**修订 v4**（`docs/acceptance_plan_walk_run.md` §6，训练前登记）：W4/R4 = 承载期平贴率（去首 15%/尾 25%）|pitch| ≤ 15°、|roll| ≤ 10° ≥ 90%，且滚动幅度比 policy/参考 ∈ [0.5, 1.5]；门 7 对走/跑库同样改用承载相 + 15°/10°；舞蹈线不变。区分度：原始 → 不过门 7；有界滚动 → 过；压平版 → 过；对策略，比值 < 0.5 判"压平曳步"、> 1.5 判"过度倾斜"。

### 10.2 新参考库（roll10 配方，门 7 承载相口径）

| 库 | 段 / 时长 | 来源 | 飞行弧数据门 | 滚动极差 |
|---|---:|---|---|---:|
| `data/motions/f1_walk_roll` | 70 段 / 391 s | UMR 现有 63 + 自行重定向 7 | — | 14° |
| `data/motions/f1_run_roll` | **49 段 / 213 s（旅行跑 189 s ≥ 180 s 目标）** | UMR 7 + 自行重定向 25 + **GMR LAFAN1 17** | 46/48 弧弹道，飞行 9.7 s | 14° |

新口径下 GMR 产率由 6/24 升到 17/24（平贴不再是主要拒绝原因）。参考目录：`data/testsets/f1_walk_accept_roll|f1_walk_holdout_roll|f1_run_accept_roll|f1_run_holdout_roll`。

### 10.3 历史策略在修订 v4 口径下重判（各自压平参考）

""" + e6b_walk + "\n" + e6b_run + "\n" + all_walk + "\n" + all_run + "\n" + run_only + """
读法：承载相口径下历史策略的平贴率在全部 12+6 段上为 93–100%（原 W4/R4 的 83–94% 失败全部来自着地/离地滚动帧被计入），但它们的 sole pitch 极差（走 13–38°、跑 23–31°）是其压平参考（3.5–9°）的 2.9–5.9 倍——压平参考下训练出的策略在着地/离地时倾斜更大，滚动比条件不过；W6/W7/W8/R6/R9 的失败与 §9 相同。**历史候选在 v4 口径下通过数不变（走 2/6、跑 0/6）。**

### 10.4 本阶段阻塞（需人工）

1. **git push 被沙箱拒绝**：会话恢复后沙箱不再允许读取 `~/.ssh` 与钥匙串（`Load key "~/.ssh/id_ed25519": Operation not permitted`、`Permission denied (publickey)`），按规则不改远程协议/凭据；本节起的提交（修订 v4、工具、roll 库）**只在本地**（`git log origin/main..main`），需人工 `git push origin main`。
2. **新训练无法启动**：gradmotion 任务从 `origin/main` 克隆仓库，roll 库与修订 v4 尚未推送，提交训练只会用到旧库；推送后按 §10.5 的命令启动。
3. **本机工具链**：沙箱同时拒读工作区外的解释器（`.venv` 的基解释器在 `~/code/Beyondminic-Weilai-X1/.python`），已用 python-build-standalone 3.11 在工作区内重建 `.venv311`（同版本 mujoco 4.0.1 / numpy 2.4.6 / onnxruntime 1.32.0），九门检查器的网格软链改指向仓库内 `F1_29DOF/mjcf/meshes`（数值逐位一致，`work/tmp/g3.json` vs 旧 JSON）。GMR 工具（Beyondminic 仓库与其 venv）与 UMR 自行重定向 venv 在沙箱内不可用：**CMU BVH 等新源的 GMR 重定向无法在本机执行**，须恢复访问后在 `work/gmr_locomotion.sh` 的基础上继续。

### 10.5 推送后的训练计划（单变量，对照已固定）

```
# 跑专用（对照 TASK_20261130_320 e1b）：判定对象按修订 v2 训练侧选择，门 = 修订 v4
bash work/gm_launch.sh 87 PRO_20261130_009 f1_run_roll_s0 data/motions/f1_run_roll "data/testsets/f1_run_accept_roll,data/testsets/f1_run_holdout_roll" "..." 0
# 走专用（对照 TASK_20261130_120 v7）
bash work/gm_launch.sh 86 PRO_20261130_008 f1_walk_roll_s0 data/motions/f1_walk_roll "data/testsets/f1_walk_accept_roll,data/testsets/f1_walk_holdout_roll" "..." 0
# 合一：走 roll 70 + 跑 roll 49 + 舞 v6 49（对照 TASK_20261130_339）
# 判定：tools/f1_acceptance_walk_run.py ... --gate7_mode loaded（W4/R4 = 承载相平贴 + 滚动比），舞蹈 A1–A5 不变，原生回放交叉核对
```
"""
    s = s.rstrip("\n") + sec
    p.write_text(s)
    # README
    r = R / "README.md"
    u = r.read_text()
    a = u.index("## Dance line status (2026-11-28)")
    add = """* **User decision B (2026-12-01: "running needs roll, data and gates may change")**: acceptance plan rev v4
  (W4/R4 = loaded-phase flatness at 15/10 deg >= 90 % + roll-excursion ratio policy/ref in [0.5, 1.5]; gate 7
  loaded mode for walk/run libraries), calibrated on final references (`work/flatness_calib.json`: raw 70/67 %,
  bounded-roll recipe 100 %). New libraries `data/motions/f1_walk_roll` (70 / 391 s) and `f1_run_roll`
  (49 / 213 s, travelling run 189 s, 17 GMR LAFAN1 segments). Historical policies re-judged under v4: loaded-phase
  flatness 93-100 % but roll ratio 2.9-5.9x their flat references -> pass counts unchanged. **Blocked on push**
  (sandbox denies ssh keys) and therefore on new training (gradmotion clones origin/main); local commits only.
  Report §10.

"""
    u = u[:a] + add + u[a:]
    r.write_text(u)
    # PROGRESS
    q = R / "PROGRESS.md"
    lines = q.read_text().split("\n")
    for i, l in enumerate(lines):
        if l.startswith("| S12 从头审核 restart"):
            lines.insert(i + 1, "| S13–S17 用户决定 B：滚动配方 + 修订 v4 | **口径定稿、roll 库建成、历史策略已重判；训练与推送被阻塞** | 修订 v4（承载相平贴 15°/10° + 滚动比 [0.5,1.5]，`docs/acceptance_plan_walk_run.md`）；校准 `work/flatness_calib.json`；`data/motions/f1_walk_roll` 70/391 s、`f1_run_roll` 49/213 s（旅行跑 189 s，GMR 17 段）；历史策略 v4 重判：承载相平贴 93–100%，滚动比 2.9–5.9× 不过，通过数不变（报告 §10）。**阻塞**：沙箱拒绝 ssh 钥匙 → `git push` 失败（本地提交 3490c6a..）；gradmotion 从 origin/main 克隆 → 新训练不能启动；GMR/UMR 外部工具链不可用。推送后按报告 §10.5 启动走/跑/合一重训 |")
            break
    q.write_text("\n".join(lines))
    print("docs written")


if __name__ == "__main__":
    main()
