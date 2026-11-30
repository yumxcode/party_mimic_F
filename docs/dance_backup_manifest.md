# 舞蹈成果保全清单（要求 1：跳舞导出的模型不要删掉）

登记时间：2026-11-30。备份位置：`backup/dance_delivery_20261128/`（本机，不入 git：`.gitignore` 的 `/backup/`、`*.pt`、`*.onnx`）。逐文件 md5 见该目录下 `manifest.json`（162 个文件，924 MB）。**此后任何走/跑/合一实验不得删除、覆盖该目录，也不得改动 `data/motions/f1/` 与 `data/testsets/f1_holdout/`**；走、跑、合一的动作库放独立目录（`data/motions/f1_walk/`、`f1_run/`、`f1_all/`）。

## 1. 交付策略 `f1_dance_v6b_s0`（gradmotion TASK_20261128_111，账号 85）

| 产物 | 路径（相对 `backup/dance_delivery_20261128/`） | 说明 |
|---|---|---|
| 策略 checkpoint | `f1_dance_v6b_s0/f1_dance_v6b_s0_last.pt`（132,479,937 B，md5 `eb678684…`） | 12k it 终态；11-30 从 gradmotion OSS 直链下载（`work/v6b_last_url.txt`），torch zip 完整（`unzip -l` 校验）。可重新导出任意片段的 ONNX |
| 验收 ONNX ×4 | `f1_dance_v6b_s0/f1_dance_v6b_s0_<clip>.onnx`（37–39 MB 各） | `dance1_subject3_255_706`、`dance2_subject1_352_795`、`dance2_subject3_300_450`（held-out）、`dance2_subject4_2835_2925`；每段内含参考动作与 kp/kd/q0/action_scale 元数据 |
| 验收记录 | `f1_dance_v6b_s0/acceptance/`（`acceptance.json/.md`、每段回放 npz/json、九门 smf5/smf8 json） | CPU MuJoCo sim2sim：A1–A5 4/4 通过 |
| 训练日志 | `f1_dance_v6b_s0/train_log.csv` | — |

gradmotion 上还保留该任务的全部 50 个片段 ONNX（`f1_dance_v6b_s0_f1_dance_v6b_s0_<clip>.onnx.pt`）与周期 checkpoint（`f1_dance_v6b_s0_ckpt_002000…012000.pt`），用 `work/gm_fetch_models.sh 85 TASK_20261128_111 <dest> [子串]` 取回；11-30 核实仍可列出/下载。

## 2. 复现与对照

| 产物 | 路径 | 说明 |
|---|---|---|
| `f1_dance_v6b_s2`（TASK_20261128_134，4/4 通过的复现） | `f1_dance_v6b_s2/`：`f1_dance_v6b_s2_last.pt`（md5 `8a7ad5ce…`）、4 个验收 ONNX、`acceptance/`、`train_log.csv` | 11-30 下载 |
| `f1_dance_v6b_s1`（TASK_20261128_112，clip 3 跌倒未过） | `f1_dance_v6b_s1/`：`f1_dance_v6b_s1_last.pt`（md5 `428405ee…`）、4 个 ONNX、`acceptance/` | 11-30 下载；保留作失败记录 |
| 原生 mjlab 交叉核对 | `native_v6b/` | TASK_20261128_135：与 CPU MuJoCo 逐帧关节差 <0.002 rad |
| 对比视频 | `videos/f1_dance_v6b_compare.mp4`（18.7 MB）、`videos/f1_dance_v1_compare.mp4`（18.7 MB） | 参考｜策略 |

## 3. 动作库与文档

| 产物 | 路径 | 说明 |
|---|---|---|
| v6 训练库 | `motions_f1_v6b/`（= `data/motions/f1/`，49 段 npz + `manifest.json`，232 s） | 与 git 中 `data/motions/f1/` 逐字节相同 |
| held-out | `testsets_f1_holdout/`（`dance2_subject3_300_450.npz` + manifest） | 从未参与训练 |
| 验收计划 / 报告 / 过门表 | `acceptance_plan.md`（修订 v2）、`sim2sim_report.md`、`retarget_gate_table.md`、`retarget_gates.md` | 11-28 版本快照；git 中为权威版本 |

历史 v5 参考策略（`eval/f1_dance_v1`、`f1_dance_v2_36k`、`f1_dance_s1/contact/flat85`、`f1_dance_v3flat_s0/s1`）的 ONNX 与记录仍在 `eval/`（不入 git），报告见 `docs/sim2sim_report.md` §3–§10；本次未复制到 backup（非交付策略，但同样不删）。

## 4. 未完成 / 风险

- gradmotion 的 OSS 直链与平台产物有保留期；本机 backup 是唯一完整副本，建议另行冷备到外部存储（未执行，不在本任务范围）。
- `f1_dance_v6b_s2/s1` 的周期 checkpoint 与 50 段 ONNX 未下载（只取了 last.pt 与验收 ONNX）。
