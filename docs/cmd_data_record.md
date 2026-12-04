# 数据清单与过门记录（命令条件生成器数据，UMR e4ea1c0）

> 2026-12-04。来源 Lee-Weather/UMR `umr_data/F1` @ e4ea1c0（提交说明「发布 F1 训练参考集和重定向轨迹」）。工具链与走跑线相同、阈值不变：`tools/f1_umr_to_pm_npz.py`（qpos→PartyMimic 50 Hz）→ `tools/f1_walkrun_recipe.py`（v7 旗标 `--widen_deg 9 --smooth 11 --pitch_thr_deg 3 --roll_thr_deg 2 --factor 0.1`，跑组加 `--plant_flight bridge_final`）→ `tools/f1_build_walk_run_library.py`（九门 + 走跑口径，整段或 4 s 滑窗）。驱动脚本 `tools/f1_cmd_data_build.py`，逐段配方记录 `work/cmd_data_build.json`；本文件由 `tools/f1_cmd_data_record.py` 生成。

## 1. 远端 vs 本地差异

| 项 | 数值 |
|---|---|
| 远端 npz（e4ea1c0） | 210 |
| 本地 11-30 版本 | 129（与远端同名文件 129/129 字节数一致，无改动） |
| 新增 | 81（cmu_slow_top25 25、from_g1_walk 29、s2_l 13、stage2_in 14），35.5 MB，已同步到 `data/umr_f1/` |
| 原始覆盖（`docs/umr_f1_inventory.md`） | 210 段 3264 s；站 24% / 慢走 60% / 走 11% / 跑 4%；侧向 23%、倒退 8%、转向 55% |

## 2. 入库结果

### `data/motions/f1_walk_cmd`：133 段 / 2013 s

| 来源组 | 段 | 时长 s | v_mean 范围 m/s | 整段过门 | 窗口 | 豁免 |
|---|---:|---:|---|---:|---:|---:|
| cmu_slow_top25 | 25 | 189 | 0.20–0.60 | 17 | 8 | 7 |
| from_g1_walk | 108 | 1824 | 0.09–0.85 | 23 | 85 | 12 |

平贴率（左/右）最小 73%；双侧内收帧比例最大 2.7%（门 ≤3%）；双支撑踝距/髋宽比最小 1.08（门 mean ≥1.15，只在双支撑帧 ≥10 时生效；无双支撑段按走跑口径只判内收，豁免 18 段）；最低穿地 -1.1 cm（容差 1.5 cm）；最小自碰距离 10.5 cm（门 ≥0.5 cm）。

### `data/motions/f1_run_cmd`：13 段 / 56 s

| 来源组 | 段 | 时长 s | v_mean 范围 m/s | 整段过门 | 窗口 | 豁免 |
|---|---:|---:|---|---:|---:|---:|
| s2_l | 9 | 42 | 1.61–2.07 | 2 | 7 | 9 |
| stage2_in | 4 | 14 | 1.05–1.76 | 4 | 0 | 1 |

平贴率（左/右）最小 93%；双侧内收帧比例最大 2.4%（门 ≤3%）；双支撑踝距/髋宽比最小 1.03（门 mean ≥1.15，只在双支撑帧 ≥10 时生效；无双支撑段按走跑口径只判内收，豁免 10 段）；最低穿地 -0.6 cm（容差 1.5 cm）；最小自碰距离 12.5 cm（门 ≥0.5 cm）。

## 3. 未入库（18 段，`work/cmd_rejected.json`）

| 段 | 原因 |
|---|---|
| cmu_slow_top25/90_26_weichai_f1_29.npz | gates:stance |
| s2_l/s2l_01_L_run1_subject5_904_1057_weichai_f1_29.npz | gates:flatness,speed v_mean 2.20 p95 2.85 |
| s2_l/s2l_03_L_run1_subject5_1960_2168_weichai_f1_29.npz | gates:flatness,stance |
| s2_l/s2l_04_L_run2_subject1_1996_2274_weichai_f1_29.npz | gates:vel,stance,speed v_mean 2.47 p95 3.20 |
| s2_l/s2l_05_L_run2_subject1_2342_2493_weichai_f1_29.npz | gates:flatness,stance,speed v_mean 2.25 p95 2.71 |
| s2_l/s2l_08_L_run2_subject4_1554_1747_weichai_f1_29.npz | gates:vel,speed v_mean 2.25 p95 2.77 |
| s2_l/s2l_09_L_run2_subject4_3494_3761_weichai_f1_29.npz | gates:vel,flatness,speed v_mean 2.65 p95 3.22 |
| s2_l/s2l_11_S_run2_subject4_2484_2577_weichai_f1_29.npz | gates:vel,speed v_mean 2.41 p95 2.85 |
| stage2_in/ACCAD_Female1_C11_-__run_turn_left_(90)_weichai_f1_29.npz | gates:flatness,stance |
| stage2_in/ACCAD_Female1_C13_-__run_turn_left_(135)_weichai_f1_29.npz | gates:stance |
| stage2_in/ACCAD_Female1_C16_-__run_turn_right__(135)_weichai_f1_29.npz | gates:stance,speed v_mean 1.98 p95 2.72 |
| stage2_in/ACCAD_Male2Ru_C12_-_run_turn_left_45_weichai_f1_29.npz | gates:flatness,speed v_mean 2.43 p95 2.84 |
| stage2_in/ACCAD_Male2Ru_C14_-_run_turn_right_90_weichai_f1_29.npz | gates:vel,flatness |
| stage2_in/ACCAD_Male2Ru_C15_-_run_turn_right_45_weichai_f1_29.npz | gates:vel,flatness |
| stage2_in/ACCAD_Male2Ru_C16_-_run_turn_right_135_weichai_f1_29.npz | gates:flatness |
| stage2_in/ACCAD_Male2Ru_C17_-_run_change_direction_weichai_f1_29.npz | gates:flatness |
| stage2_in/ACCAD_Male2Ru_C7_-_run_backwards_t2_weichai_f1_29.npz | gates:vel,flatness |
| stage2_in/HDM05_HDM_dg_07-01_02_120_weichai_f1_29.npz | gates:arm |

说明：速度超包络 = 跑段 v_mean > 2.4 或 v_p95 > 2.7 m/s（F1 包络，≥3.0 不可行）；flatness = 支撑期脚掌平贴率 < 90%；vel = 关节速度超限；stance = 站距/内收；arm = 手臂饱和/腕 ROM。**没有放松任何物理可行性门（穿地 / 自碰 / 关节限位 / 速度）**；只沿用走跑口径（无双支撑只判内收；源钉死腕豁免）。

## 4. 生成器训练集（`tools/f1_cmd_dataset.py`，`work/locogen/dataset_v1.json`）

库 = f1_walk（71 段 385 s）+ f1_walk_cmd（133 段 2013 s）+ f1_run_e1g（39 段 161 s）+ f1_run_cmd（13 段 56 s），左右镜像（镜像规则由 MJCF 关节轴推导、FK 逐刚体核对误差 0）。逐帧标签：相位（左脚触地 0 / 右脚 0.5）、步频、命令 = 1 s 平滑的偏航系根速度 (vx, vy, ω)、模式（走/跑/站立）。

| 模式 | 帧数 | 时长 s | 速度 p5/50/95 m/s | 步频 p5/50/95 步/s |
|---|---:|---:|---|---|
| walk | 210130 | 4203 | 0.09/0.43/0.92 | 0.36/1.39/2.63 |
| run | 18494 | 370 | 0.13/1.55/2.30 | 0.43/2.38/3.57 |
| stand | 32426 | 649 | 0.00/0.04/0.13 | 0.11/0.41/2.63 |

行走速度分布（秒）：0.0–0.2: 629, 0.2–0.4: 1260, 0.4–0.6: 1082, 0.6–0.8: 804, 0.8–1.0: 299, 1.0–1.2: 83, 1.2–1.4: 27, 1.4–1.6: 12, 1.6–2.0: 4

