#!/bin/bash
# sim2real fix #2 - final-arm queue on ucloud (v2, after the r2a result; single GPU, serial):
#   T1 = dr_v1 + IMU tilt DR +-1 deg in the observation (dose control of T0), no reward terms
#   F3 = dr_v1_lite + root-xy position kernel only (level k1: weight 0.25, sigma 0.05 m; no velocity / slip term)
#   F4 = dr_v1_lite + tilt +-1 deg + k1        (only if T1 and F3 are both eligible)
#   DT = dr_v1_lite + tilt +-1 deg             (only if T1 is eligible and F3 is not)
#   D-s1 / C-s1 = seed-1 replicates of D and of the control (dr_v1, ankle x0.5, no reward terms)
# Eligibility = tools/f1_fix2_select_level.py --rank off against the A22 seed-0 delivery (gates A1-A5, tracking and
# slip guards, all perturbed probes complete). Each run exports its deploy ONNX and starts the CPU eval matrix itself.
set -uo pipefail
cd /workspace/party_mimic_F
L=/root/ucloud-tmp/fix2; PY=/workspace/PartyMimic/.venv/bin/python; S=scripts/f1_ucloud_sim2real_train_fix2.sh
H="100,2000,6000,11999"
eligible() { $PY tools/f1_fix2_select_level.py --dir $L/eval --base old --tag "$1" --rank off --select 2>&1 | grep '^SELECT' | awk '{print $2}'; }

bash $S arm dr_v1_t1 none 1 > $L/t1.log 2>&1; echo "t1 rc=$? $(date)"
T1=$(eligible f1_dance_dr_v1_t1_a50_s0_ucloud_tilt); echo "T1 eligible: $T1"
bash $S arm dr_v1_lite k1 0 > $L/f3.log 2>&1; echo "f3 rc=$? $(date)"
F3=$(eligible f1_dance_drlite_k1_a50_s0_ucloud); echo "F3 eligible: $F3"
if [ "$T1" != NONE ] && [ "$F3" != NONE ]; then
  bash $S arm dr_v1_lite_t1 k1 1 12000 4096 "$H" f1_dance_drlitet1_k1_a50_s0_ucloud > $L/f4.log 2>&1; echo "f4 rc=$? $(date)"
elif [ "$T1" != NONE ]; then
  bash $S arm dr_v1_lite_t1 none 1 12000 4096 "$H" f1_dance_drlitet1_a50_s0_ucloud > $L/dt.log 2>&1; echo "dt rc=$? $(date)"
fi
SEED=1 bash $S arm dr_v1_lite none 0 12000 4096 "$H" f1_dance_drlite_a50_s1_ucloud > $L/ds1.log 2>&1; echo "ds1 rc=$? $(date)"
SEED=1 bash $S arm dr_v1 none 0 12000 4096 "$H" f1_dance_dr_v1_a50_s1_ucloud > $L/cs1.log 2>&1; echo "cs1 rc=$? $(date)"
sleep 420  # let the eval matrix of the last run finish before the job (and its process group) ends
echo "QUEUE_DONE $(date)"
