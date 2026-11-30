#!/usr/bin/env python3
"""Acceptance plan revision v4 (user-authorized roll-aware flatness): rewrite the W4/R4 row and append the revision."""
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "docs/acceptance_plan_walk_run.md"
s = p.read_text()
old = '''| W4 / R4 | 回放支撑期脚底平贴率 | 左右脚均 ≥ **90%** | 与 A4 同（用户关注"踮脚 / 侧脚"）；跑步支撑期短，门 7 自身的 ≥10 支撑帧下限作有效性检查 |'''
new = '''| W4 / R4 | 回放**承载期**脚底平贴率 + 滚动保真 | 左右脚均 ≥ **90%**：支撑段去首 **15%**/尾 **25%**（着地/离地滚动相不计）后 \\|pitch\\| ≤ **15°** 且 \\|roll\\| ≤ **10°**；且滚动幅度比 policy/参考 ∈ [0.5, 1.5] | 修订 v4（用户授权，2026-12-01）：走/跑本身需要足跟-足尖滚动，平贴只约束承载相（防"踮脚 / 侧脚"），由源数据校准（`work/flatness_calib.json`：未压平原始重定向承载期平贴 走 70% / 跑 67% → 不过；有界滚动配方 走 100% / 跑 100% → 过）；滚动幅度比保证策略不把滚动压平（中位支撑段 sole pitch 极差之比） |'''
assert old in s, "W4 row not found"
s = s.replace(old, new)
add = '''
- **修订 v4（2026-12-01，用户授权："跑步不需要那么平贴，本身是需要滚动的。数据和验收门都可以改"）**。在新训练提交前定稿：
  1. **W4 / R4 口径**：平贴率只在每个支撑段的**承载相**上计（去首 15% / 尾 25%，各 ≥ 2 帧；着地与离地滚动相不计），角度限放宽为 |pitch| ≤ 15°、|roll| ≤ 10°，仍要求左右脚均 ≥ 90%；并新增**滚动幅度比**（policy 与参考各自支撑段 sole pitch 极差的中位数之比）∈ [0.5, 1.5]，保证策略保留参考的足跟-足尖滚动而非把脚压平。门 7（数据）对走/跑库同样改用承载相 + 15°/10°（`tools/check_motion_f1.py --gate7_mode loaded --pitch_lim 15 --roll_lim 10`，建库 `--gate7_mode loaded --pitch_lim 15 --roll_lim 10`），舞蹈线门 7 与 A1–A5 不变。
  2. **校准**（`work/flatness_calib.json`，参考 npz 逐段）：未压平的原始重定向承载期平贴率中位 走 70% / 跑 67%（≥90% 的段仅 11% / 3%——滚动相侵吞承载相，脚尖朝下 8–10°）；有界滚动配方（支撑期压平阈值 pitch 10° / roll 8°、×0.3、不压摆动沿，其余同 e1b）承载期平贴率 走 100% / 跑 100%（≥90% 的段 99% / 97%），滚动极差 走 22° / 跑 10°（v7 压平版 6.6° / 8.3°；原始 64° / 36°）。因此新配方取"有界滚动"：保留 ≤10° 的滚动与 ≤18° 的离地极值，消除踮脚式承载。
  3. **区分度**：原始（滚动侵吞承载相）→ 不过门 7；有界滚动 → 过；压平版 → 过；对策略，滚动幅度比对"压平曳步"（极差→0）判不过。
  4. 适用范围：此后新建的走/跑参考库（roll10）与重训；v7/e1b 参考下的历史判定（§4、§9）保留原口径并列，不回溯改判。其余 W/R 门、判定片段、舞蹈门不变。
'''
s = s.rstrip("\n") + "\n" + add
p.write_text(s)
print("plan updated")
