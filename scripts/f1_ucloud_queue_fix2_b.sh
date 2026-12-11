#!/bin/bash
# sim2real fix #2 - queue B4 on ucloud (replaces job B3 after F3; serial on the single GPU):
#   wait for F3's eval, stop B3's seed-1 run of D (it is re-run below),
#   FT2 = fine-tune of F3 with the IMU tilt DR (+-1 deg) in the observation (only if F3 is eligible),
#   FT  = fine-tune of D  with the IMU tilt DR (+-1 deg) in the observation,
#   D-s1 / C-s1 = seed-1 replicates of D and of the control (dr_v1, ankle x0.5, no reward terms),
#   then the eligibility / ranking table of all candidates (tools/f1_fix2_select_level.py -> select_final.md).
set -uo pipefail
cd /workspace/party_mimic_F
L=/root/ucloud-tmp/fix2; PY=/workspace/PartyMimic/.venv/bin/python
S=scripts/f1_ucloud_sim2real_train_fix2.sh; F=scripts/f1_ucloud_fix2_finetune.sh; H="100,2000,6000,11999"
eligible() { $PY tools/f1_fix2_select_level.py --dir $L/eval --base old --tag "$1" --rank off --select 2>&1 | grep '^SELECT' | awk '{print $2}'; }
wait_eval() { until [ -f "$L/eval/$1__acceptance/acceptance.json" ] && [ "$(ls $L/eval/$1__*.json 2>/dev/null | wc -l)" -ge 45 ]; do sleep 20; done; sleep 5; }

wait_eval f1_dance_drlite_k1_a50_s0_ucloud
F3=$(eligible f1_dance_drlite_k1_a50_s0_ucloud); echo "F3 eligible: $F3 $(date)"
pkill -f "bash scripts/f1_ucloud_queue_fix2.sh" 2>/dev/null; pkill -f "f1_dance_drlite_a50_s1_ucloud" 2>/dev/null; sleep 10
nvidia-smi --query-gpu=memory.used --format=csv,noheader
if [ "$F3" != NONE ]; then
  WXY=0.25 XYSTD=0.05 bash $F f1_dance_drlite_k1_t1ft_a50_s0_ucloud $L/train/f1_dance_drlite_k1_a50_s0_ucloud/last.pt 3000 \
    dr_v1_lite_t1 > $L/ft2.log 2>&1; echo "ft2 rc=$? $(date)"
  wait_eval f1_dance_drlite_k1_t1ft_a50_s0_ucloud
fi
bash $F f1_dance_drlite_t1ft_a50_s0_ucloud $L/train/f1_dance_drlite_a50_s0_ucloud/last.pt 3000 dr_v1_lite_t1 > $L/ft.log 2>&1
echo "ft rc=$? $(date)"
wait_eval f1_dance_drlite_t1ft_a50_s0_ucloud
SEED=1 bash $S arm dr_v1_lite none 0 12000 4096 "$H" f1_dance_drlite_a50_s1_ucloud > $L/ds1.log 2>&1; echo "ds1 rc=$? $(date)"
SEED=1 bash $S arm dr_v1 none 0 12000 4096 "$H" f1_dance_dr_v1_a50_s1_ucloud > $L/cs1.log 2>&1; echo "cs1 rc=$? $(date)"
sleep 420
$PY tools/f1_fix2_select_level.py --dir $L/eval --base old --tag f1_dance_drlite_a50_s0_ucloud \
  --tag f1_dance_drlite_k1_a50_s0_ucloud --tag f1_dance_drlite_t1ft_a50_s0_ucloud \
  --tag f1_dance_drlite_k1_t1ft_a50_s0_ucloud > $L/select_final.md 2>&1
echo "QUEUE_DONE $(date)"
