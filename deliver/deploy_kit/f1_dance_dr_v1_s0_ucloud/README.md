# f1_dance_dr_v1_s0_ucloud — sim2real DR control (ankle action_scale x1.0)

**对照组**（2026-12-10，ucloud）：与 `f1_dance_dr_v1_a50_s0_ucloud` 完全相同的 dr_v1 配置、49 段 v6 舞蹈库、
12k it / 4096 envs / seed 0、上游 `8ee9894`，唯一差别是踝 action_scale 保持基线的 **1.0078 / 1.2133 rad**
（x1.0）。用于回答“踝 action_scale 缩小到底带来什么”。

## 文件

| 文件 | 内容 |
|---|---|
| `f1_dance_dr_v1_s0_ucloud_deploy.onnx`（35 MB） | 部署图，接口同 `f1_dance_dr_v1_a50_s0_ucloud` |
| `f1_dance_dr_v1_s0_ucloud_deploy.yaml` | action_scale 踝 1.0078/1.2133（基线值） |
| `f1_dance_dr_v1_s0_ucloud_deploy.check.npz` | 冒烟输入 + torch 输出 |
| `reference/dance2_subject4_6300_6450.npz` | 同一选定舞蹈参考 |
| `manifest.json` / `manifest.csv` | 片段与回放指标 |

## Checkpoint

`eval/f1_dance_dr_v1_s0_ucloud/last.pt`（135,278,337 B，md5 `902a155cd0d3d6e3ed13da264d158e38`，12k it / 4096 envs / seed 0）。
`.pt` 被 `.gitignore` 忽略且 >5 MB，未入 git；本地与 ucloud `/root/ucloud-tmp/sim2real_out/` 各一份。详见
`eval/f1_dance_dr_v1_s0_ucloud/CHECKPOINT.md`。

## 结果（CPU MuJoCo，ucloud）

| 项 | DR x1.0（本包） | DR x0.5（交付包） | 旧策略 f1_dance_v6b_s0 |
|---|---|---|---|
| nominal joint_err | 0.0456 | **0.0445** | 0.0540 |
| nominal 踝误差 / 踝力矩 | 0.0588 / 9.34 | **0.0578 / 8.26** | 0.0665 / 9.99 |
| nominal 双撑 wy_std | 0.400 | **0.374** | 0.390 |
| com_lean（com_body 局部 −3 cm ⇒ 全身 ≈−0.56 cm） | **跌倒 74/249**，pitch_rel 10.96°，com_x_rel +8.61 cm | **成功 249/249**，pitch_rel 1.52°，com_x_rel −0.82 cm | 跌倒 74/249，pitch_rel 7.58°，com_x_rel +6.81 cm |
| real_proxy | 跌倒 55/249 | 跌倒 62/249 | 跌倒 51–66/249 |
| 全身等效 CoM 扫描（选定舞蹈；0.56/1.5/2.6/3.2 cm） | 0.56 跌倒 74；1.5/2.6/3.2 跌倒 78/118/106 | 0.56 **完成 249**；1.5/2.6/3.2 跌倒 125/80/87 | 0.56 跌倒 73；1.5/2.6/3.2 跌倒 82/108/94 |

结论：dr_v1 单独（x1.0）改善了 nominal 跟踪与双撑误差，但**不能**修复 CoM 后仰缺口（选定舞蹈同样在 74 帧
跌倒、后仰更大；部署旧参考 0.56–3.2 cm 全部完成 750）；踝 action_scale x0.5 才是让策略在 com_body 局部 −3 cm
（全身 −0.56 cm）下完成整段、把整段后仰从 7.58° 压到 1.52° 的关键；但**用户全身 +2.6–3.2 cm 仍未覆盖**
（全身等效扫描 1.5/2.6/3.2 cm 下分别跌倒 125/80/87 帧）。
后续 dr_v2（com_range x ±0.17 m ⇒ 全身 ±3.2 cm，踝 x0.5 重训 12k it）已证伪；dr_v3 躯干 payload
（≤6 kg、±0.21 m ⇒ 全身 ±3.3 cm）在 dance1 上单撑 −9.6 %、覆盖 0.56–2.6 cm，但 3.2 cm 跌倒、选定舞蹈
全跌倒；gap #3 仍 blocked，需确认 CoM_x 定义与部署目标（见报告 §12.6）。
训练侧 12k：sim_r 0.8485、term_frac 0.00053、ep_len 135.9。
