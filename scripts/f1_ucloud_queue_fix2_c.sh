#!/bin/bash
# sim2real fix #2 - queue C on ucloud (audit round 2; serial on the single GPU, 12k it / 4096 envs each).
#   S2 / S1  = dr_v1 + normalised slip term only (-1.0 and -0.25 at v0 0.1 m/s; no kernel, no velocity term):
#              single-variable isolation of the slip term of r2a at two doses
#   sc1 / td2 = the two terms that target the structure of the slip (scripts/f1_ucloud_fix2_td.sh): swing clearance
#              (the foot must be above 8 cm while the reference foot swings; the dominant slip class) and the
#              pre-touchdown horizontal speed (the class first suspected; a tested negative control)
#   FT2 fine-tune seed 2 (from F3 s0)                       = third fine-tune run of the candidate package
#   old s2 / D s2 / F3 s1 / F3 s2                           = third seeds of the control, dr_v1_lite and F3
#   FT2 fine-tunes from F3 s1 and from F3 s2 (seed 1)       = fine-tune runs on the other F3 seeds
#   L1 / L3 / r2b                                           = the remaining pre-registered reward-scan levels
# Each run exports its deploy ONNX and starts scripts/f1_ucloud_eval_fix2.sh (tool v2.1) by itself. The training
# script returns 0 even when the training failed, so the exit status is read from its "=== train ... rc=N ===" line;
# a failed run is retried once.
# Aggregation rule (written before the results, see docs/sim2sim_report_fix2.md §9.9): per configuration the median
# and the range over the 3 seeds; no package is chosen from the seed with the best number.
set -uo pipefail
cd /workspace/party_mimic_F
L=/root/ucloud-tmp/fix2; PY=/workspace/PartyMimic/.venv/bin/python
S=scripts/f1_ucloud_sim2real_train_fix2.sh; F=scripts/f1_ucloud_fix2_finetune.sh; T=scripts/f1_ucloud_fix2_td.sh; H="100,2000,6000,11999"
step() { echo "[$(date +%H:%M:%S)] $*"; }
wait_eval() { until [ -f "$L/eval/$1__acceptance/acceptance.json" ] && [ "$(ls $L/eval/$1__*.json 2>/dev/null | wc -l)" -ge 45 ]; do sleep 20; done; sleep 5; }
train_rc() { grep -h "=== train $1 rc=" "$2" | tail -1 | sed 's/.* rc=\([0-9]*\) .*/\1/'; }
arm() { # name seed profile level tag  -> runs the 12k-it training, retries once if the training failed
  local NAME=$1 SEED=$2 PROFILE=$3 LEVEL=$4 TAG=$5
  local LOG=$L/q_$NAME.log RC
  for attempt in 1 2; do
    step "$NAME (attempt $attempt)"
    SEED=$SEED bash $S arm $PROFILE $LEVEL 0 12000 4096 "$H" $TAG > $LOG 2>&1
    RC=$(train_rc $TAG $LOG); [ -z "$RC" ] && RC=99
    echo "$NAME rc=$RC $(date +%H:%M:%S)"
    if [ "$RC" = 0 ] && [ -f "$L/train/$TAG/${TAG}_deploy.onnx" ]; then return 0; fi
    sleep 30
  done
  echo "$NAME FAILED twice $(date)" >> $L/queue_c_failures.txt
}
ft() { # name seed tag init_ckpt
  local NAME=$1 SEED=$2 TAG=$3 INIT=$4
  local LOG=$L/q_$NAME.log RC
  for attempt in 1 2; do
    step "$NAME (attempt $attempt)"
    WXY=0.25 XYSTD=0.05 SEED=$SEED bash $F $TAG $INIT 3000 dr_v1_lite_t1 > $LOG 2>&1
    RC=$(grep -h "rc=" $LOG | tail -1 | sed 's/.* rc=\([0-9]*\).*/\1/'); [ -z "$RC" ] && RC=99
    echo "$NAME rc=$RC $(date +%H:%M:%S)"
    if [ "$RC" = 0 ] && [ -f "$L/train/$TAG/${TAG}_deploy.onnx" ]; then return 0; fi
    sleep 30
  done
  echo "$NAME FAILED twice $(date)" >> $L/queue_c_failures.txt
}

slarm() { # name arm tag  -> slip-structure arm of scripts/f1_ucloud_fix2_td.sh, retried once if the training failed
  local NAME=$1 ARM=$2 TAG=$3
  local LOG=$L/q_$NAME.log RC
  for attempt in 1 2; do
    step "$NAME (attempt $attempt)"
    bash $T train $ARM $TAG > $LOG 2>&1
    RC=$(train_rc $TAG $LOG); [ -z "$RC" ] && RC=99
    echo "$NAME rc=$RC $(date +%H:%M:%S)"
    if [ "$RC" = 0 ] && [ -f "$L/train/$TAG/${TAG}_deploy.onnx" ]; then return 0; fi
    sleep 30
  done
  echo "$NAME FAILED twice $(date)" >> $L/queue_c_failures.txt
}

arm s2 0 dr_v1 s2 f1_dance_dr_v1_s2_a50_s0_ucloud
arm s1 0 dr_v1 s1 f1_dance_dr_v1_s1_a50_s0_ucloud
slarm sc1 sc1 f1_dance_dr_v1_sc1_a50_s0_ucloud
slarm td2 td2 f1_dance_dr_v1_td2_a50_s0_ucloud
ft ft2s2 2 f1_dance_drlite_k1_t1ft_a50_s2_ucloud $L/train/f1_dance_drlite_k1_a50_s0_ucloud/last.pt
wait_eval f1_dance_drlite_k1_t1ft_a50_s2_ucloud
arm cs2 2 dr_v1 none f1_dance_dr_v1_a50_s2_ucloud
arm ds2 2 dr_v1_lite none f1_dance_drlite_a50_s2_ucloud
arm f3s1 1 dr_v1_lite k1 f1_dance_drlite_k1_a50_s1_ucloud
arm f3s2 2 dr_v1_lite k1 f1_dance_drlite_k1_a50_s2_ucloud
ft ft2f3s1 1 f1_dance_drlite_k1_t1ft_f3s1_a50_s1_ucloud $L/train/f1_dance_drlite_k1_a50_s1_ucloud/last.pt
wait_eval f1_dance_drlite_k1_t1ft_f3s1_a50_s1_ucloud
ft ft2f3s2 1 f1_dance_drlite_k1_t1ft_f3s2_a50_s1_ucloud $L/train/f1_dance_drlite_k1_a50_s2_ucloud/last.pt
wait_eval f1_dance_drlite_k1_t1ft_f3s2_a50_s1_ucloud
arm L1 0 dr_v1 L1 f1_dance_dr_v1_L1_a50_s0_ucloud
arm L3 0 dr_v1 L3 f1_dance_dr_v1_L3_a50_s0_ucloud
arm r2b 0 dr_v1 r2b f1_dance_dr_v1_r2b_a50_s0_ucloud
wait_eval f1_dance_dr_v1_r2b_a50_s0_ucloud
$PY tools/f1_s2r_tables.py --dir $L/eval --tag old="A22 s0" --tag f1_dance_dr_v1_a50_s1_ucloud="C s1" --tag f1_dance_dr_v1_a50_s2_ucloud="C s2" \
  --tag f1_dance_drlite_a50_s0_ucloud="D s0" --tag f1_dance_drlite_a50_s1_ucloud="D s1" --tag f1_dance_drlite_a50_s2_ucloud="D s2" \
  --tag f1_dance_drlite_k1_t1ft_a50_s0_ucloud="FT2 a" --tag f1_dance_drlite_k1_t1ft_a50_s1_ucloud="FT2 b" \
  --tag f1_dance_drlite_k1_t1ft_a50_s2_ucloud="FT2 c" --tag f1_dance_drlite_k1_t1ft_f3s1_a50_s1_ucloud="FT2 d" \
  --tag f1_dance_drlite_k1_t1ft_f3s2_a50_s1_ucloud="FT2 e" > $L/tables_seeds3.md 2>&1
$PY tools/f1_s2r_tables.py --dir $L/eval --tag old="A22" --tag f1_dance_dr_v1_rL2_a50_s0_ucloud="R-L2" --tag f1_dance_dr_v1_L1_a50_s0_ucloud="L1" \
  --tag f1_dance_dr_v1_L3_a50_s0_ucloud="L3" --tag f1_dance_dr_v1_r2a_a50_s0_ucloud="r2a" --tag f1_dance_dr_v1_r2b_a50_s0_ucloud="r2b" \
  --tag f1_dance_dr_v1_s1_a50_s0_ucloud="S1" --tag f1_dance_dr_v1_s2_a50_s0_ucloud="S2" \
  --tag f1_dance_dr_v1_sc1_a50_s0_ucloud="SC1" --tag f1_dance_dr_v1_td2_a50_s0_ucloud="TD2" > $L/tables_reward_scan.md 2>&1
echo "QUEUE_C_DONE $(date)"
