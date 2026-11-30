| 片段 | 原生 mjlab 归一化回报 @8k（@12k） | 原生进度 | CPU MuJoCo 跌倒 | CPU MuJoCo 未过门 |
|---|---:|---:|---|---|
| `B3_walk1_weichai_f1_29` | 0.932（0.922） | 1.00 | 否 | — 通过 |
| `Male2_B10_turn_left_45_weichai_f1_29` | 0.953（0.954） | 1.00 | 否 | W6 |
| `Female1_B5_walk_backwards_weichai_f1_29` | 0.933（0.938） | 1.00 | 否 | — 通过 |
| `LAFAN_walk_s1_weichai_f1_29` | 0.878（0.882） | 1.00 | 否 | W4, W8 |
| `LAFAN_slow_walk1_s2_weichai_f1_29` | nan（nan） | 0.00 | 否 | W6, W7 |
| `Male2_B9_turn_left_90_weichai_f1_29` | nan（nan） | 0.00 | 否 | W6 |
| `LAFAN_run_moderate_s2_weichai_f1_29` | 0.858（0.836） | 1.00 | 否 | R4, R9 |
| `M2_C13_run_turn_left_135_weichai_f1_29` | 0.822（0.721） | 1.00 | 否 | R4, R9 |
| `M2_C4_run_to_walk_weichai_f1_29` | 0.856（0.843） | 1.00 | 否 | R4, R9 |
| `F1_C14_run_turn_right__90_weichai_f1_29` | 0.896（0.891） | 1.00 | 否 | R4, R6, R9 |
| `CMU_run_accM_C4_weichai_f1_29` | nan（nan） | 0.00 | 否 | R4, R7, R8, R9 |
| `C7_run_backwards_weichai_f1_29` | nan（nan） | 0.00 | 否 | R4, R6, R9 |
| `dance1_subject3_255_706` | 0.931（0.935） | 1.00 | 否 | — 通过 |
| `dance2_subject1_352_795` | 0.913（0.913） | 1.00 | 否 | — 通过 |
| `dance2_subject4_2835_2925` | 0.952（0.949） | 1.00 | 否 | — 通过 |
| `dance2_subject3_300_450` | nan（nan） | 0.00 | 否 | — 通过 |

原生评估覆盖：152 段库片段 + 16 段验收片段，8k：失败 0 段，库片段归一化回报 min 0.637 / mean 0.921 / max 0.986（141 段）；12k：失败 0 段，总体帧加权回报 0.9185（8k 0.9285）。
| checkpoint | 2k | 4k | 6k | **8k** | 10k | 12k |
|---|---:|---:|---:|---:|---:|---:|
| 原生帧加权归一化回报 | 0.9241（失败 0） | 0.9258（失败 0） | 0.9276（失败 0） | 0.9285（失败 0） | 0.9222（失败 0） | 0.9185（失败 0） |
