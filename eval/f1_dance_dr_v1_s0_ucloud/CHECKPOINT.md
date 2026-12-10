# Checkpoint — f1_dance_dr_v1_s0_ucloud (DR control, ankle action_scale x1.0)

| 项 | 值 |
|---|---|
| 文件 | `eval/f1_dance_dr_v1_s0_ucloud/last.pt` |
| 大小 | 135,278,337 B (129 MiB) |
| md5 | `902a155cd0d3d6e3ed13da264d158e38` |
| 训练 | ucloud, PartyMimic 8ee9894, 49-clip v6 dance library, dr_v1, ankle action_scale x1.0, 12k it / 4096 envs / seed 0 |
| 12k 指标 | sim_r 0.8485, term_frac 0.00053, ep_len 135.9 (`train_log.csv`) |
| 产物 | `../f1_dance_dr_v1_s0_ucloud_baked.onnx` (selected clip, obs_history+time_step), `deliver/deploy_kit/f1_dance_dr_v1_s0_ucloud/` (deploy ONNX + yaml + check.npz) |

`.pt` 被 `.gitignore` 忽略且 >5 MB，未入 git；本文件与 ucloud `/root/ucloud-tmp/sim2real_out/` 各保留一份。
重新导出：
```bash
cd /workspace/PartyMimic
PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT=1.0 PYTHONPATH=/workspace/PartyMimic/src \
  .venv/bin/python tools/export_deploy_onnx.py /path/to/last.pt out_deploy.onnx
```
