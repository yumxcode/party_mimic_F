# 走 / 跑过门记录（F1 29DOF，UMR 数据 + 走跑配方 v7）

生成：`tools/f1_build_walk_run_library.py`；九门阈值不变；走跑口径与配方见 `docs/walk_run_gates.md`。**v7 配方**（本版）：支撑期压平 pitch >3°、roll >2° 的部分 ×0.1（v9/w9 为 4°/3° ×0.2），其余步骤相同。来源：**UMR 现有数据** 或 **UMR 自行重定向**（本机 UMR main@f1dd366）。w9 配方版的库归档在 `data/motions/f1_walk_w9recipe|f1_run_w9recipe`（记录用）。

## walk：70 段 / 381 s（UMR 现有 63 段 359 s；UMR 自行重定向 7 段 22 s）；v_mean 0.15–1.59 m/s

| 片段 | 来源 | 窗口 | 时长 s | v_mean | 平贴 % L/R | 内收 % | 双支撑比 mean | 地面 min | 自碰 min | 豁免 |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `Male1_B22_side_left_weichai_f1_29` | UMR 现有数据 | 整段 | 4.6 | 0.15 | 100/100 | 0.0 | 1.19 | +0.006 | 0.160 | — |
| `LAFAN_slow_walk1_s1_weichai_f1_29` | UMR 现有数据 | 整段 | 10.0 | 0.17 | 100/100 | 0.0 | 1.27 | +0.006 | 0.188 | — |
| `Male2_B23_side_right_weichai_f1_29` | UMR 现有数据 | 整段 | 3.0 | 0.17 | 100/100 | 0.0 | 1.38 | +0.005 | 0.151 | — |
| `LAFAN_pause_restart_walk3_s3_weichai_f1_29` | UMR 现有数据 | 整段 | 8.1 | 0.17 | 100/98 | 0.0 | 1.25 | +0.002 | 0.147 | — |
| `Male1_B23_side_right_weichai_f1_29` | UMR 现有数据 | 整段 | 3.6 | 0.18 | 100/100 | 0.0 | 1.18 | +0.000 | 0.159 | — |
| `Female1_B22_side_left_weichai_f1_29` | UMR 现有数据 | [0,200) | 4.0 | 0.19 | 100/100 | 15.2 | 1.25 | -0.001 | 0.176 | — |
| `Male2_B14_turn_right_45_weichai_f1_29` | UMR 现有数据 | 整段 | 4.1 | 0.19 | 99/100 | 0.0 | 1.20 | +0.003 | 0.148 | — |
| `LAFAN_slow_arc_left_s4_weichai_f1_29` | UMR 现有数据 | 整段 | 5.0 | 0.19 | 100/100 | 0.0 | 1.28 | +0.006 | 0.186 | — |
| `LAFAN_slow_walk3_s3_weichai_f1_29` | UMR 现有数据 | 整段 | 10.0 | 0.20 | 100/100 | 0.0 | 1.27 | +0.001 | 0.147 | — |
| `CMU_111_26_side_left_weichai_f1_29` | UMR 现有数据 | 整段 | 2.0 | 0.21 | 100/100 | 0.0 | 1.36 | +0.003 | 0.158 | — |
| `Male2_B22_side_left_weichai_f1_29` | UMR 现有数据 | 整段 | 2.5 | 0.21 | 100/100 | 0.0 | 1.26 | +0.004 | 0.149 | — |
| `LAFAN_slow_walk2_s4_weichai_f1_29` | UMR 现有数据 | 整段 | 10.0 | 0.21 | 100/97 | 0.0 | 1.35 | +0.001 | 0.097 | — |
| `CMU_111_26_side_right_weichai_f1_29` | UMR 现有数据 | 整段 | 2.1 | 0.22 | 100/100 | 0.0 | 1.31 | +0.003 | 0.178 | — |
| `CMU_82_08_weichai_f1_29` | UMR 现有数据 | 整段 | 14.2 | 0.23 | 100/100 | 0.0 | 1.41 | +0.000 | 0.161 | — |
| `HDM05_tr01_sidestep_pause_switch_weichai_f1_29` | UMR 现有数据 | [0,200) | 4.0 | 0.24 | 100/100 | 4.7 | 1.21 | +0.001 | 0.144 | — |
| `LAFAN_slow_arc_left_s1_weichai_f1_29` | UMR 现有数据 | 整段 | 5.0 | 0.27 | 100/100 | 0.0 | 1.25 | +0.003 | 0.152 | — |
| `HDM05_bk01_sidestep_pause_switch_weichai_f1_29` | UMR 现有数据 | [0,200) | 4.0 | 0.30 | 100/100 | 4.3 | 1.23 | +0.004 | 0.168 | — |
| `100STYLE_Neutral_side_right_weichai_f1_29` | UMR 现有数据 | 整段 | 4.0 | 0.31 | 100/100 | 0.0 | 1.23 | +0.000 | 0.174 | — |
| `HDM05_left_01_weichai_f1_29` | UMR 现有数据 | 整段 | 4.5 | 0.32 | 100/100 | 0.0 | 1.35 | +0.003 | 0.150 | — |
| `CMU_91_27_weichai_f1_29` | UMR 现有数据 | 整段 | 8.0 | 0.34 | 100/100 | 0.0 | 1.27 | +0.003 | 0.163 | — |
| `Male2_C25_quick_side_right_weichai_f1_29` | UMR 现有数据 | 整段 | 2.0 | 0.34 | 100/95 | 0.0 | 1.55 | +0.003 | 0.155 | — |
| `HDM05_left_02_weichai_f1_29` | UMR 现有数据 | 整段 | 4.5 | 0.34 | 100/100 | 0.0 | 1.30 | +0.003 | 0.186 | — |
| `CMU_41_02_arc_left_weichai_f1_29` | UMR 现有数据 | 整段 | 2.4 | 0.34 | 100/100 | 0.0 | 1.20 | +0.002 | 0.184 | — |
| `CMU_41_03_sidestep_right_weichai_f1_29` | UMR 现有数据 | 整段 | 2.4 | 0.37 | 94/100 | 0.0 | 1.34 | -0.001 | 0.185 | — |
| `CMU_91_10_weichai_f1_29` | UMR 现有数据 | [0,200) | 4.0 | 0.37 | 100/100 | 0.0 | 1.11 | +0.002 | 0.159 | — |
| `LAFAN_pause_restart_multiple_s3_weichai_f1_29` | UMR 现有数据 | 整段 | 8.1 | 0.38 | 100/98 | 0.0 | 1.36 | -0.001 | 0.137 | — |
| `B4_stand_to_walk_back_weichai_f1_29` | UMR 现有数据 | 整段 | 7.6 | 0.38 | 100/100 | 0.0 | 1.34 | -0.001 | 0.162 | — |
| `CMU_41_02_arc_right_weichai_f1_29` | UMR 现有数据 | 整段 | 2.4 | 0.39 | 100/100 | 0.0 | 1.61 | +0.003 | 0.169 | — |
| `HDM05_back_01_weichai_f1_29` | UMR 现有数据 | 整段 | 4.5 | 0.39 | 100/100 | 0.0 | 1.20 | +0.001 | 0.159 | — |
| `LAFAN_slow_arc_right_s1_weichai_f1_29` | UMR 现有数据 | 整段 | 5.0 | 0.39 | 100/100 | 0.0 | 1.55 | +0.009 | 0.178 | — |
| `Male2_C24_quick_side_left_weichai_f1_29` | UMR 现有数据 | 整段 | 2.0 | 0.41 | 100/100 | 0.0 | 1.53 | +0.006 | 0.158 | — |
| `HDM05_back_02_weichai_f1_29` | UMR 现有数据 | 整段 | 4.5 | 0.42 | 100/100 | 0.0 | 1.30 | +0.003 | 0.186 | — |
| `Male1_C24_quick_side_left_weichai_f1_29` | UMR 现有数据 | 整段 | 3.0 | 0.43 | 100/97 | 0.0 | 1.27 | +0.006 | 0.171 | — |
| `HDM05_tr03_diagonal_left_weichai_f1_29` | UMR 现有数据 | 整段 | 2.6 | 0.43 | 100/100 | 0.0 | 1.43 | +0.002 | 0.164 | — |
| `Male1_C25_quick_side_right_weichai_f1_29` | UMR 现有数据 | 整段 | 3.3 | 0.44 | 95/98 | 0.0 | 1.35 | +0.003 | 0.167 | — |
| `B1_stand_to_walk_weichai_f1_29` | UMR 现有数据 | 整段 | 6.2 | 0.45 | 100/100 | 0.0 | 1.25 | -0.000 | 0.162 | — |
| `Male1_Walk_B16_turn_change_weichai_f1_29` | UMR 现有数据 | 整段 | 12.1 | 0.47 | 100/100 | 0.0 | 1.22 | +0.003 | 0.144 | — |
| `Female1_C25_sidestep_right_weichai_f1_29` | UMR 现有数据 | 整段 | 2.0 | 0.47 | 96/95 | 0.0 | 1.35 | +0.001 | 0.142 | — |
| `CMU_40_02_arc_right_weichai_f1_29` | UMR 现有数据 | 整段 | 2.4 | 0.47 | 100/100 | 0.0 | 1.14 | +0.003 | 0.168 | stance:no_double_support(ds=2,adduct 0.00%) |
| `CMU_40_02_arc_left_weichai_f1_29` | UMR 现有数据 | 整段 | 2.4 | 0.49 | 100/100 | 0.0 | 1.24 | +0.005 | 0.162 | stance:no_double_support(ds=9,adduct 0.00%) |
| `Female1_B2_walk_to_stand_t2_weichai_f1_29` | UMR 现有数据 | 整段 | 4.9 | 0.53 | 100/100 | 0.0 | 1.33 | +0.000 | 0.161 | — |
| `Female1_B16_walk_turn_change_direction_weichai_f1_29` | UMR 现有数据 | 整段 | 11.0 | 0.54 | 100/100 | 0.0 | 1.33 | -0.001 | 0.160 | — |
| `Male1_Walk_B15_turn_around_weichai_f1_29` | UMR 现有数据 | 整段 | 11.4 | 0.55 | 100/100 | 0.0 | 1.22 | +0.003 | 0.151 | — |
| `Female1_B5_walk_backwards_weichai_f1_29` | UMR 现有数据 | 整段 | 11.5 | 0.55 | 100/100 | 0.0 | 1.31 | -0.001 | 0.173 | — |
| `Male1_Walk_B4_stand_to_walk_back_weichai_f1_29` | UMR 现有数据 | [450,648) | 4.0 | 0.59 | 72/82 | 0.0 | 1.23 | -0.001 | 0.162 | — |
| `Female1_B15_walk_turn_around_weichai_f1_29` | UMR 现有数据 | 整段 | 10.6 | 0.61 | 100/100 | 0.0 | 1.25 | -0.000 | 0.163 | — |
| `Female1_B11_walk_turn_left_135_weichai_f1_29` | UMR 现有数据 | 整段 | 9.4 | 0.63 | 100/100 | 0.0 | 1.26 | -0.000 | 0.167 | — |
| `Female1_B9_walk_turn_left_90_weichai_f1_29` | UMR 现有数据 | 整段 | 7.1 | 0.64 | 100/100 | 0.0 | 1.29 | -0.001 | 0.165 | — |
| `Male1_Walk_B10_turn_left_45_weichai_f1_29` | UMR 现有数据 | 整段 | 8.4 | 0.66 | 100/100 | 0.0 | 1.31 | +0.002 | 0.154 | — |
| `CMU_82_14_weichai_f1_29` | UMR 现有数据 | [0,200) | 4.0 | 0.68 | 100/100 | 0.0 | 1.11 | +0.000 | 0.163 | — |
| `LAFAN_walk_s1_weichai_f1_29` | UMR 现有数据 | 整段 | 8.0 | 0.68 | 100/100 | 0.0 | 1.22 | +0.001 | 0.156 | — |
| `Female1_B14_walk_turn_right_135_weichai_f1_29` | UMR 现有数据 | 整段 | 9.0 | 0.70 | 100/100 | 1.8 | 1.26 | -0.000 | 0.163 | — |
| `Female1_B7_walk_backwards_turn_forwards_weichai_f1_29` | UMR 现有数据 | 整段 | 8.7 | 0.71 | 100/100 | 0.0 | 1.49 | -0.002 | 0.165 | — |
| `Female1_B10_walk_turn_left_45_weichai_f1_29` | UMR 现有数据 | 整段 | 7.9 | 0.72 | 100/100 | 0.0 | 1.33 | -0.001 | 0.165 | — |
| `CMU_07_03_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.5 | 0.76 | 100/99 | 0.0 | 1.28 | +0.005 | 0.130 | — |
| `Male2_B15_turn_around_weichai_f1_29` | UMR 现有数据 | 整段 | 7.5 | 0.79 | 100/100 | 0.0 | 1.23 | +0.001 | 0.155 | — |
| `Male2_B10_turn_left_45_weichai_f1_29` | UMR 现有数据 | 整段 | 6.0 | 0.80 | 100/100 | 0.0 | 1.17 | +0.001 | 0.152 | — |
| `B3_walk1_weichai_f1_29` | UMR 现有数据 | 整段 | 7.6 | 0.80 | 100/100 | 0.0 | 1.43 | -0.001 | 0.162 | — |
| `Male2_B11_turn_left_135_weichai_f1_29` | UMR 现有数据 | 整段 | 6.5 | 0.82 | 100/100 | 0.0 | 1.26 | +0.000 | 0.157 | — |
| `Female1_B13_walk_turn_right_45_weichai_f1_29` | UMR 现有数据 | [150,350) | 4.0 | 0.83 | 74/93 | 0.0 | 1.23 | -0.004 | 0.159 | stance:no_double_support(ds=9,adduct 0.00%) |
| `Male2_B4_stand_to_walk_backwards_weichai_f1_29` | UMR 现有数据 | [50,230) | 3.6 | 0.88 | 100/100 | 0.0 | 1.14 | +0.002 | 0.158 | stance:no_double_support(ds=4,adduct 0.00%) |
| `Male2_B13_turn_right_90_weichai_f1_29` | UMR 现有数据 | 整段 | 5.6 | 0.89 | 100/93 | 0.0 | 1.27 | +0.002 | 0.144 | — |
| `CMU_82_12_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.4 | 0.92 | 100/100 | 0.0 | 1.23 | -0.000 | 0.132 | arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `CMU_35_02_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.4 | 0.96 | 99/100 | 0.0 | 1.27 | +0.003 | 0.143 | — |
| `CMU_35_07_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.0 | 0.98 | 100/100 | 0.0 | 1.25 | +0.004 | 0.144 | stance:no_double_support(ds=6,adduct 0.00%) |
| `CMU_07_07_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.2 | 0.98 | 100/100 | 0.0 | 1.38 | +0.000 | 0.133 | stance:no_double_support(ds=2,adduct 0.00%) |
| `CMU_07_01_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.6 | 1.01 | 100/100 | 0.0 | 1.25 | +0.006 | 0.137 | — |
| `Male2_B14_turn_right_45_t2_weichai_f1_29` | UMR 现有数据 | [50,250) | 4.0 | 1.08 | 100/99 | 0.0 | 1.13 | +0.002 | 0.139 | stance:no_double_support(ds=5,adduct 0.00%) |
| `CMU_07_10_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.5 | 1.19 | 100/100 | 0.0 | 1.26 | +0.004 | 0.135 | — |
| `S007_QkWalk1_weichai_f1_29` | UMR 现有数据 | 整段 | 2.6 | 1.59 | 100/100 | 0.0 | 1.33 | +0.001 | 0.147 | — |

### 未入库（38 段，原因）

| 片段 | 原因 | v_mean | v_p95 |
|---|---|---:|---:|
| `100style_locomotion/100STYLE_ArmsBySide_side_left_weichai_f1_29.npz` | gates:stance | 0.34 | 0.77 |
| `100style_locomotion/100STYLE_ArmsBySide_side_right_weichai_f1_29.npz` | gates:stance | 0.35 | 0.79 |
| `100style_locomotion/100STYLE_Neutral_side_left_weichai_f1_29.npz` | gates:stance | 0.37 | 0.76 |
| `accad_capability_candidates/Female1_C24_quick_side_left_weichai_f1_29.npz` | gates:stance | 1.35 | 2.57 |
| `accad_capability_candidates/Female1_C25_quick_side_right_weichai_f1_29.npz` | gates:stance | 1.24 | 2.47 |
| `accad_capability_candidates/Male2_C9_back_run_turn_forward_weichai_f1_29.npz` | gates:vel | 1.87 | 2.51 |
| `accad_capability_candidates/_deferred/Female1_B23_side_right_weichai_f1_29.npz` | gates:flatness,stance | 0.62 | 1.10 |
| `accad_capability_candidates/_deferred/Female1_C9_back_run_turn_forward_weichai_f1_29.npz` | gates:stance,speed v_mean 2.45 p95 3.35 | 2.45 | 3.35 |
| `accad_capability_candidates/_deferred/Male2_C8_back_run_to_stand_weichai_f1_29.npz` | gates:vel,flatness | 1.13 | 2.08 |
| `accad_female1_running/F1_C15_run_turn_right__45_weichai_f1_29.npz` | gates:flatness,speed v_mean 2.55 p95 2.83 | 2.55 | 2.83 |
| `accad_female1_running/F1_C16_run_turn_right__135_weichai_f1_29.npz` | gates:stance,speed v_mean 1.99 p95 2.71 | 1.99 | 2.71 |
| `accad_female1_running/F1_C20_run_to_jump_to_walk_weichai_f1_29.npz` | gates:flatness | 1.49 | 2.52 |
| `accad_male2_running/M2_C12_run_turn_left_45_weichai_f1_29.npz` | gates:flatness,speed v_mean 2.43 p95 2.87 | 2.43 | 2.87 |
| `accad_male2_running/M2_C14_run_turn_right_90_weichai_f1_29.npz` | gates:vel,flatness | 1.86 | 2.55 |
| `accad_male2_running/M2_C15_run_turn_right_45_weichai_f1_29.npz` | gates:vel,flatness | 1.99 | 2.57 |
| `accad_male2_running/M2_C16_run_turn_right_135_weichai_f1_29.npz` | gates:flatness | 1.78 | 2.62 |
| `accad_male2_running/M2_C17_run_change_direction_weichai_f1_29.npz` | gates:flatness | 2.13 | 2.66 |
| `accad_male2_running/M2_C19_run_to_jump_to_walk_weichai_f1_29.npz` | gates:stance,speed v_mean 1.74 p95 3.10 | 1.74 | 3.10 |
| `accad_male2_running/M2_C7_run_backwards_t2_weichai_f1_29.npz` | gates:vel,flatness | 2.00 | 2.39 |
| `accad_running/C3_Run_f1.npz` | gates:vel,flatness,stance,speed v_mean 3.45 p95 3.84 | 3.45 | 3.84 |
| `accad_running/M2_C3_run_weichai_f1_29.npz` | gates:vel,flatness,speed v_mean 2.57 p95 2.97 | 2.57 | 2.97 |
| `accad_running/M2_C5_walk_to_run_weichai_f1_29.npz` | gates:vel,speed v_mean 1.83 p95 2.84 | 1.83 | 2.84 |
| `accad_running/S008_Run1_weichai_f1_29.npz` | gates:flatness,speed v_mean 2.43 p95 3.97 | 2.43 | 3.97 |
| `accad_running/S009_Sprint1_weichai_f1_29.npz` | gates:flatness | 1.82 | 2.46 |
| `accad_walking_extra/Male1_Walk_B13_turn_right_45_weichai_f1_29.npz` | gates:flatness | 0.62 | 0.92 |
| `cmu_capability_candidates/CMU_12_04_slow_side_left_weichai_f1_29.npz` | gates:flatness | 0.14 | 0.21 |
| `cmu_capability_candidates/CMU_12_04_slow_side_right_weichai_f1_29.npz` | gates:flatness | 0.14 | 0.18 |
| `cmu_capability_candidates/CMU_35_27_side_left_weichai_f1_29.npz` | gates:arm | 0.23 | 0.48 |
| `cmu_capability_candidates/CMU_35_27_side_right_weichai_f1_29.npz` | gates:arm | 0.22 | 0.40 |
| `cmu_run/CMU_run_35_17_weichai_f1_29.npz` | gates:speed v_mean 2.42 p95 2.64 | 2.42 | 2.64 |
| `cmu_run/CMU_run_accF_C4_weichai_f1_29.npz` | gates:flatness,speed v_mean 1.30 p95 2.71 | 1.30 | 2.71 |
| `cmu_run/CMU_run_accM_C5_weichai_f1_29.npz` | gates:vel,speed v_mean 1.95 p95 2.96 | 1.95 | 2.96 |
| `hdm05_capability_candidates/HDM05_mm02_diagonal_right_weichai_f1_29.npz` | gates:stance | 0.29 | 0.53 |
| `hdm05_locomotion/HDM05_right_01_weichai_f1_29.npz` | gates:stance | 0.34 | 0.57 |
| `hdm05_locomotion/HDM05_right_02_weichai_f1_29.npz` | gates:stance | 0.37 | 0.67 |
| `lafan1_locomotion/LAFAN_run_fast_s4_weichai_f1_29.npz` | gates:vel,speed v_mean 2.32 p95 2.70 | 2.32 | 2.70 |
| `lafan1_locomotion/LAFAN_slow_arc_left_s3_weichai_f1_29.npz` | gates:vel,height,flatness,stance | 0.20 | 0.35 |
| `lafan1_locomotion/LAFAN_slow_arc_right_s3_weichai_f1_29.npz` | gates:self | 0.17 | 0.29 |

## run：33 段 / 115 s（UMR 现有 7 段 29 s；UMR 自行重定向 26 段 86 s）；v_mean 0.02–2.40 m/s

| 片段 | 来源 | 窗口 | 时长 s | v_mean | 平贴 % L/R | 内收 % | 双支撑比 mean | 地面 min | 自碰 min | 豁免 |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `CMU_run_h4d_s1_weichai_f1_29_w0` | UMR 自行重定向 | [0,200) | 4.0 | 0.02 | 100/100 | 0.0 | 1.31 | +0.002 | 0.118 | — |
| `CMU_run_h4d_s4_weichai_f1_29_w0` | UMR 自行重定向 | [0,200) | 4.0 | 0.06 | 100/100 | 0.0 | 1.29 | -0.006 | 0.129 | — |
| `CMU_run_h4d_s1_weichai_f1_29_w1` | UMR 自行重定向 | [200,400) | 4.0 | 0.14 | 100/100 | 0.0 | 1.31 | +0.002 | 0.118 | stance:no_double_support(ds=0,adduct 0.00%) |
| `CMU_run_h4d_s4_weichai_f1_29_w1` | UMR 自行重定向 | [250,450) | 4.0 | 0.22 | 100/100 | 0.0 | 1.29 | -0.006 | 0.129 | stance:no_double_support(ds=0,adduct 0.00%) |
| `CMU_run_h4d_s3_weichai_f1_29_w0` | UMR 自行重定向 | [200,400) | 4.0 | 0.26 | 100/100 | 0.0 | 1.41 | -0.005 | 0.096 | stance:no_double_support(ds=3,adduct 0.00%) |
| `CMU_run_h4d_s3_weichai_f1_29_w1` | UMR 自行重定向 | [400,600) | 4.0 | 0.30 | 100/100 | 0.0 | 1.41 | -0.005 | 0.096 | stance:no_double_support(ds=0,adduct 0.00%) |
| `C2_Run_to_stand_f1` | UMR 现有数据 | [50,250) | 4.0 | 0.36 | 100/100 | 0.8 | 1.42 | -0.004 | 0.175 | — |
| `C5_Walk_to_run_f1` | UMR 现有数据 | [0,200) | 4.0 | 0.58 | 100/100 | 3.3 | 1.33 | -0.003 | 0.158 | — |
| `C6_stand_to_run_backwards_weichai_f1_29` | UMR 现有数据 | 整段 | 7.5 | 0.68 | 100/100 | 0.0 | 1.31 | +0.001 | 0.171 | — |
| `M2_C6_stand_to_run_backwards_weichai_f1_29` | UMR 自行重定向 | 整段 | 5.8 | 0.69 | 100/98 | 0.3 | 1.33 | +0.000 | 0.159 | — |
| `C4_Run_to_walk_f1` | UMR 现有数据 | [50,177) | 2.5 | 0.94 | 100/100 | 0.0 | 1.35 | -0.004 | 0.160 | — |
| `M2_C1_stand_to_run_weichai_f1_29` | UMR 自行重定向 | 整段 | 4.1 | 0.96 | 99/100 | 0.0 | 1.24 | +0.002 | 0.143 | — |
| `CMU_08_03_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.9 | 1.09 | 100/100 | 0.0 | 1.36 | +0.000 | 0.134 | stance:no_double_support(ds=1,adduct 0.00%); arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `CMU_08_01_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.3 | 1.14 | 100/100 | 0.0 | 1.35 | +0.001 | 0.134 | stance:no_double_support(ds=6,adduct 0.00%); arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `M2_C18_run_to_hop_to_walk_weichai_f1_29` | UMR 自行重定向 | [100,226) | 2.5 | 1.21 | 100/100 | 0.0 | 1.28 | -0.003 | 0.132 | stance:no_double_support(ds=3,adduct 0.00%) |
| `F1_C14_run_turn_right__90_weichai_f1_29` | UMR 自行重定向 | 整段 | 4.3 | 1.22 | 100/100 | 0.0 | 1.28 | -0.000 | 0.143 | — |
| `CMU_08_06_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.5 | 1.23 | 100/100 | 0.0 | 1.33 | -0.000 | 0.124 | stance:no_double_support(ds=3,adduct 0.00%); arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `CMU_08_09_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.4 | 1.24 | 100/100 | 0.0 | 1.33 | +0.002 | 0.137 | stance:no_double_support(ds=9,adduct 0.00%); arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `CMU_08_08_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.4 | 1.25 | 100/100 | 0.0 | 1.33 | +0.002 | 0.131 | stance:no_double_support(ds=2,adduct 0.00%); arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `Female1_C8_back_run_to_stand_weichai_f1_29` | UMR 现有数据 | 整段 | 4.4 | 1.26 | 100/100 | 0.0 | 1.36 | -0.004 | 0.163 | — |
| `M2_C4_run_to_walk_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.9 | 1.40 | 100/100 | 0.0 | 1.33 | -0.006 | 0.150 | stance:no_double_support(ds=0,adduct 0.00%) |
| `M2_C4_run_to_walk_a_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.9 | 1.40 | 100/100 | 0.0 | 1.35 | -0.007 | 0.149 | stance:no_double_support(ds=3,adduct 0.00%) |
| `F1_C19_run_to_hop_to_walk_weichai_f1_29` | UMR 自行重定向 | 整段 | 4.2 | 1.58 | 100/99 | 1.4 | 1.30 | -0.004 | 0.165 | stance:no_double_support(ds=7,adduct 1.43%) |
| `Female1_C10_back_run_stop_forward_weichai_f1_29` | UMR 现有数据 | [0,200) | 4.0 | 1.60 | 98/95 | 2.0 | 1.52 | -0.005 | 0.158 | arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `F1_C10_run_backwards_stop_run_forward_weichai_f1_29` | UMR 自行重定向 | [0,200) | 4.0 | 1.60 | 98/95 | 0.4 | 1.58 | -0.004 | 0.155 | arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `LAFAN_run_moderate_s2_weichai_f1_29` | UMR 现有数据 | 整段 | 3.0 | 1.64 | 100/100 | 0.0 | 1.12 | +0.002 | 0.114 | stance:no_double_support(ds=0,adduct 0.00%) |
| `F1_C13_run_turn_left__135_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.9 | 1.70 | 100/91 | 2.8 | 1.33 | -0.002 | 0.144 | stance:no_double_support(ds=3,adduct 2.80%); arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `M2_C11_run_turn_left_90_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.8 | 1.74 | 95/100 | 1.4 | 1.26 | -0.001 | 0.135 | stance:no_double_support(ds=0,adduct 1.42%) |
| `M2_C13_run_turn_left_135_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.1 | 1.75 | 94/100 | 0.0 | 1.68 | -0.002 | 0.157 | — |
| `M2_C9_run_backwards_turn_run_forward_weichai_f1_29` | UMR 自行重定向 | 整段 | 3.6 | 1.87 | 93/100 | 0.0 | 1.35 | -0.002 | 0.162 | stance:no_double_support(ds=5,adduct 0.00%) |
| `F1_C11_run_turn_left__90_weichai_f1_29` | UMR 自行重定向 | 整段 | 2.3 | 1.97 | 98/97 | 2.6 | 1.31 | -0.010 | 0.129 | stance:no_double_support(ds=6,adduct 2.59%); arm:source_pinned_wrist(left_wrist_pitch_joint) |
| `CMU_run_16_35_weichai_f1_29` | UMR 自行重定向 | 整段 | 1.1 | 2.13 | 100/100 | 0.0 | 1.27 | -0.002 | 0.140 | stance:no_double_support(ds=0,adduct 0.00%) |
| `CMU_run_35_18_weichai_f1_29` | UMR 自行重定向 | 整段 | 1.2 | 2.40 | 100/100 | 0.0 | 1.26 | -0.002 | 0.117 | stance:no_double_support(ds=6,adduct 0.00%); arm:source_pinned_wrist(left_wrist_pitch_joint) |

### 未入库（38 段，原因）

| 片段 | 原因 | v_mean | v_p95 |
|---|---|---:|---:|
| `100style_locomotion/100STYLE_ArmsBySide_side_left_weichai_f1_29.npz` | gates:stance | 0.34 | 0.77 |
| `100style_locomotion/100STYLE_ArmsBySide_side_right_weichai_f1_29.npz` | gates:stance | 0.35 | 0.79 |
| `100style_locomotion/100STYLE_Neutral_side_left_weichai_f1_29.npz` | gates:stance | 0.37 | 0.76 |
| `accad_capability_candidates/Female1_C24_quick_side_left_weichai_f1_29.npz` | gates:stance | 1.35 | 2.57 |
| `accad_capability_candidates/Female1_C25_quick_side_right_weichai_f1_29.npz` | gates:stance | 1.24 | 2.47 |
| `accad_capability_candidates/Male2_C9_back_run_turn_forward_weichai_f1_29.npz` | gates:vel | 1.87 | 2.51 |
| `accad_capability_candidates/_deferred/Female1_B23_side_right_weichai_f1_29.npz` | gates:flatness,stance | 0.62 | 1.10 |
| `accad_capability_candidates/_deferred/Female1_C9_back_run_turn_forward_weichai_f1_29.npz` | gates:stance,speed v_mean 2.45 p95 3.35 | 2.45 | 3.35 |
| `accad_capability_candidates/_deferred/Male2_C8_back_run_to_stand_weichai_f1_29.npz` | gates:vel,flatness | 1.13 | 2.08 |
| `accad_female1_running/F1_C15_run_turn_right__45_weichai_f1_29.npz` | gates:flatness,speed v_mean 2.55 p95 2.83 | 2.55 | 2.83 |
| `accad_female1_running/F1_C16_run_turn_right__135_weichai_f1_29.npz` | gates:stance,speed v_mean 1.99 p95 2.71 | 1.99 | 2.71 |
| `accad_female1_running/F1_C20_run_to_jump_to_walk_weichai_f1_29.npz` | gates:flatness | 1.49 | 2.52 |
| `accad_male2_running/M2_C12_run_turn_left_45_weichai_f1_29.npz` | gates:flatness,speed v_mean 2.43 p95 2.87 | 2.43 | 2.87 |
| `accad_male2_running/M2_C14_run_turn_right_90_weichai_f1_29.npz` | gates:vel,flatness | 1.86 | 2.55 |
| `accad_male2_running/M2_C15_run_turn_right_45_weichai_f1_29.npz` | gates:vel,flatness | 1.99 | 2.57 |
| `accad_male2_running/M2_C16_run_turn_right_135_weichai_f1_29.npz` | gates:flatness | 1.78 | 2.62 |
| `accad_male2_running/M2_C17_run_change_direction_weichai_f1_29.npz` | gates:flatness | 2.13 | 2.66 |
| `accad_male2_running/M2_C19_run_to_jump_to_walk_weichai_f1_29.npz` | gates:stance,speed v_mean 1.74 p95 3.10 | 1.74 | 3.10 |
| `accad_male2_running/M2_C7_run_backwards_t2_weichai_f1_29.npz` | gates:vel,flatness | 2.00 | 2.39 |
| `accad_running/C3_Run_f1.npz` | gates:vel,flatness,stance,speed v_mean 3.45 p95 3.84 | 3.45 | 3.84 |
| `accad_running/M2_C3_run_weichai_f1_29.npz` | gates:vel,flatness,speed v_mean 2.57 p95 2.97 | 2.57 | 2.97 |
| `accad_running/M2_C5_walk_to_run_weichai_f1_29.npz` | gates:vel,speed v_mean 1.83 p95 2.84 | 1.83 | 2.84 |
| `accad_running/S008_Run1_weichai_f1_29.npz` | gates:flatness,speed v_mean 2.43 p95 3.97 | 2.43 | 3.97 |
| `accad_running/S009_Sprint1_weichai_f1_29.npz` | gates:flatness | 1.82 | 2.46 |
| `accad_walking_extra/Male1_Walk_B13_turn_right_45_weichai_f1_29.npz` | gates:flatness | 0.62 | 0.92 |
| `cmu_capability_candidates/CMU_12_04_slow_side_left_weichai_f1_29.npz` | gates:flatness | 0.14 | 0.21 |
| `cmu_capability_candidates/CMU_12_04_slow_side_right_weichai_f1_29.npz` | gates:flatness | 0.14 | 0.18 |
| `cmu_capability_candidates/CMU_35_27_side_left_weichai_f1_29.npz` | gates:arm | 0.23 | 0.48 |
| `cmu_capability_candidates/CMU_35_27_side_right_weichai_f1_29.npz` | gates:arm | 0.22 | 0.40 |
| `cmu_run/CMU_run_35_17_weichai_f1_29.npz` | gates:speed v_mean 2.42 p95 2.64 | 2.42 | 2.64 |
| `cmu_run/CMU_run_accF_C4_weichai_f1_29.npz` | gates:flatness,speed v_mean 1.30 p95 2.71 | 1.30 | 2.71 |
| `cmu_run/CMU_run_accM_C5_weichai_f1_29.npz` | gates:vel,speed v_mean 1.95 p95 2.96 | 1.95 | 2.96 |
| `hdm05_capability_candidates/HDM05_mm02_diagonal_right_weichai_f1_29.npz` | gates:stance | 0.29 | 0.53 |
| `hdm05_locomotion/HDM05_right_01_weichai_f1_29.npz` | gates:stance | 0.34 | 0.57 |
| `hdm05_locomotion/HDM05_right_02_weichai_f1_29.npz` | gates:stance | 0.37 | 0.67 |
| `lafan1_locomotion/LAFAN_run_fast_s4_weichai_f1_29.npz` | gates:vel,speed v_mean 2.32 p95 2.70 | 2.32 | 2.70 |
| `lafan1_locomotion/LAFAN_slow_arc_left_s3_weichai_f1_29.npz` | gates:vel,height,flatness,stance | 0.20 | 0.35 |
| `lafan1_locomotion/LAFAN_slow_arc_right_s3_weichai_f1_29.npz` | gates:self | 0.17 | 0.29 |

## 留出参考过门记录（补记，2026-12-02，修订 v6）

| 留出片段 | 参考版本 | 配方 | 九门（`--gate7_mode loaded --pitch_lim 15 --roll_lim 10`，smf 8） | W6 参考 p50 / p90（cm） | 步频（步/s） | 滚动极差（°） |
|---|---|---|---|---|---|---|
| `LAFAN_slow_walk1_s2_weichai_f1_29` | v5（`f1_walk_holdout_roll`） | roll10 | 全过（门 7 100/100） | 6.3 / 18.6 | 0.50 | 12.2 |
| `LAFAN_slow_walk1_s2_weichai_f1_29` | **v6（`f1_walk_holdout_roll_v6`）** | roll10 + 支撑期脚锁 IK（`--lock --lock_iters 12 --lock_damp 0.02`） | 全过（门 7 100/100） | **0.25 / 0.45** | 0.56 | 8.6 |
| `Male2_B9_turn_left_90_weichai_f1_29` | v5（`f1_walk_holdout_roll`） | roll10 | 全过（门 7 100/100） | 3.4 / 33.6 | 1.09 | 12.3 |
| `Male2_B9_turn_left_90_weichai_f1_29` | 脚锁重建（7 变体） | roll10 + 脚锁 IK（iters 3–12 / damp 0.02–0.1 / ramp 3–10 / 死带 0–6 cm） | **不过**：joint_velocities、stance_openness（ds gap 1.11 < 1.15） | 0.4–1.6 / 0.8–7.4 | 0.79 | 24–34 |

结论：慢走留出参考重建可行并登记为 v6；转向留出参考在保持九门的前提下无法把 W6 参考值压到门内，按用户决定维持 v5 参考并接受该段 W6 p90 不可达。
