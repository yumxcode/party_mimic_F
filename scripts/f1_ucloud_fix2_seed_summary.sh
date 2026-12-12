#!/bin/bash
# Three-seed summary of the fix-#2 arms (tools/f1_fix2_seed_summary.py; rule pre-registered in the report, section 9.9.1).
set -uo pipefail
cd /workspace/party_mimic_F
L=/root/ucloud-tmp/fix2
MUJOCO_GL=disable /workspace/PartyMimic/.venv/bin/python tools/f1_fix2_seed_summary.py --dir $L/eval \
  --base "old config (dr_v1)=$(printf '%s,' old f1_dance_dr_v1_a50_s1_ucloud f1_dance_dr_v1_a50_s2_ucloud)" \
  --config "D (dr_v1_lite)=$(printf '%s,' f1_dance_drlite_a50_s0_ucloud f1_dance_drlite_a50_s1_ucloud f1_dance_drlite_a50_s2_ucloud)" \
  --config "F3 (D + kernel k1)=$(printf '%s,' f1_dance_drlite_k1_a50_s0_ucloud f1_dance_drlite_k1_a50_s1_ucloud f1_dance_drlite_k1_a50_s2_ucloud)" \
  --config "FT2 fine-tune from F3 s0=$(printf '%s,' f1_dance_drlite_k1_t1ft_a50_s0_ucloud f1_dance_drlite_k1_t1ft_a50_s1_ucloud f1_dance_drlite_k1_t1ft_a50_s2_ucloud)" \
  --config "FT2 fine-tune from F3 s1/s2=$(printf '%s,' f1_dance_drlite_k1_t1ft_f3s1_a50_s1_ucloud f1_dance_drlite_k1_t1ft_f3s2_a50_s1_ucloud)" \
  --config "FT (D + tilt fine-tune)=f1_dance_drlite_t1ft_a50_s0_ucloud" \
  --json $L/seeds3_summary.json > $L/tables_seeds3_summary.md 2>&1
echo "summary rc=$?"
cat $L/tables_seeds3_summary.md
