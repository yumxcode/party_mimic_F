#!/bin/bash
# sim2real fix #2 - queue D on ucloud (audit round 2): the two arms that target the structure of the stance-foot slip
# found by tools/f1_slip_decomp.py (82-88 % of the force-weighted slip = the robot's foot drags on the ground while
# the reference foot is in mid-swing).  Serial on the single GPU, 12k it / 4096 envs / seed 0 each:
#   sc1 = swing-clearance term only (scripts/f1_ucloud_fix2_td.sh; the foot must be above 8 cm while the reference
#         foot swings; w -1.0) - targets the dominant class
#   td2 = pre-touchdown horizontal speed term only (w -4.0 at v0 0.3 m/s) - the class first suspected; a tested
#         negative control
# Each run exports its deploy ONNX and starts scripts/f1_ucloud_eval_fix2.sh (tool v2.1) by itself; the training
# script returns 0 even when the training failed, so the exit status is read from its "=== train ... rc=N ===" line;
# a failed run is retried once.  Then the two comparison tables are written next to the eval JSONs.
# Submitted 2026-12-13: the first run of this queue (2026-12-12 14:17 UTC) was killed when the instance was shut
# down (SC1 at it 8000 of 12000, TD2 never started, no eval of either arm was produced).
# Dry run of the control flow with stub scripts: python3 work/_test_queue_d.py
set -uo pipefail
cd /workspace/party_mimic_F
L="${QD_L:-/root/ucloud-tmp/fix2}"; PY="${QD_PY:-/workspace/PartyMimic/.venv/bin/python}"; T="${QD_T:-scripts/f1_ucloud_fix2_td.sh}"
mkdir -p "$L"
step() { echo "[$(date +%H:%M:%S)] $*"; }
wait_eval() { until [ -f "$L/eval/$1__acceptance/acceptance.json" ] && [ "$(ls $L/eval/$1__*.json 2>/dev/null | wc -l)" -ge 45 ]; do sleep 20; done; sleep 5; }
train_rc() { grep -h "=== train $1 rc=" "$2" | tail -1 | sed 's/.* rc=\([0-9]*\) .*/\1/'; }
slarm() { # name arm tag
  local NAME=$1
  local ARM=$2
  local TAG=$3
  local LOG=$L/q_$NAME.log
  local RC
  for attempt in 1 2; do
    step "$NAME (attempt $attempt)"
    SEED=0 bash $T train $ARM $TAG > $LOG 2>&1
    RC=$(train_rc $TAG $LOG)
    [ -z "$RC" ] && RC=99
    echo "$NAME rc=$RC $(date +%H:%M:%S)"
    if [ "$RC" = 0 ] && [ -f "$L/train/$TAG/${TAG}_deploy.onnx" ]; then
      wait_eval $TAG
      echo "$NAME eval done $(date +%H:%M:%S)"
      return 0
    fi
    sleep 30
  done
  echo "$NAME FAILED twice $(date)" >> $L/queue_d_failures.txt
}
step "queue D start"
slarm sc1 sc1 f1_dance_dr_v1_sc1_a50_s0_ucloud
slarm td2 td2 f1_dance_dr_v1_td2_a50_s0_ucloud
E=$L/eval
MUJOCO_GL=disable $PY tools/f1_s2r_tables.py --dir $E --tag old="A22" --tag f1_dance_dr_v1_sc1_a50_s0_ucloud=SC1 \
  --tag f1_dance_dr_v1_td2_a50_s0_ucloud=TD2 > $L/tables_SC1TD2.md 2>&1
$PY tools/f1_slip_decomp.py $E/f1_dance_dr_v1_sc1_a50_s0_ucloud__nominal.npz $E/f1_dance_dr_v1_td2_a50_s0_ucloud__nominal.npz \
  --json $L/slip_decomp_sc1td2.json > $L/slip_decomp_sc1td2.txt 2>&1
echo "QUEUE_D_DONE $(date)"
