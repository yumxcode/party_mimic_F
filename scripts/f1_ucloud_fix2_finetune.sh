#!/bin/bash
# sim2real fix #2 - fine-tune arm on ucloud: start from the last.pt of a trained arm (partymimic.train --init: weights
# of the world model / policy / critic, fresh optimizers) and continue briefly with the IMU tilt DR (+-1 deg) in the
# policy observation. The from-scratch tilt arms lose held-out foot flatness (T0 +-2 deg: A4 77.5 / 49.8; T1 +-1 deg:
# 89.6 / 100), so this is the dose control: a short exposure from a trained checkpoint.
# usage: bash scripts/f1_ucloud_fix2_finetune.sh <TAG> <init last.pt> [iterations=3000] [profile=dr_v1_lite_t1]
#        env WXY / XYSTD / WVXY / WSLIP / SLIPV0 = reward terms of the init arm (default all 0), SEED (default 0)
set -uo pipefail
M=/workspace/PartyMimic
cd $M
L=/root/ucloud-tmp/fix2; O=$L/train
TAG="$1"; INIT="$2"; IT="${3:-3000}"; PROFILE="${4:-dr_v1_lite_t1}"
RC=0
echo "=== finetune $TAG: init=$INIT it=$IT profile=$PROFILE tilt_in_obs=1 w_xy=${WXY:-0} std_xy=${XYSTD:-0.05} w_vxy=${WVXY:-0} w_slip=${WSLIP:-0} seed=${SEED:-0} $(date) ==="
rm -rf "logs/$TAG"
PM_HOOK=/workspace/party_mimic_F/scripts/f1_fix2_hook.py PM_HOOK_AT="50,500,1500,$((IT - 1))" PM_F1_DR_PROFILE="$PROFILE" \
PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 PM_F1_W_ROOT_XY="${WXY:-0}" PM_F1_ROOT_XY_STD="${XYSTD:-0.05}" \
PM_F1_W_ROOT_VXY="${WVXY:-0}" PM_F1_W_FOOT_SLIP="${WSLIP:-0}" PM_F1_FOOT_SLIP_V0="${SLIPV0:-0}" \
  .venv/bin/python -u -m partymimic.train --robot f1 --log_dir "logs/$TAG" --seed "${SEED:-0}" --iterations "$IT" \
    --num_envs 4096 --motion_dir /workspace/party_mimic_F/data/motions/f1 --ckpt_every 1000 --log_every 50 \
    --init "$INIT" || RC=$?
echo "=== finetune $TAG rc=$RC $(date) ==="
mkdir -p "$O/$TAG"
cp logs/$TAG/train_log.csv logs/$TAG/args.json "$O/$TAG/" 2>/dev/null
cp logs/$TAG/last.pt logs/$TAG/ckpt_*.pt "$O/$TAG/" 2>/dev/null
if [ -f "logs/$TAG/last.pt" ]; then
  PM_F1_DR_PROFILE="$PROFILE" PM_F1_ANKLE_SCALE_MULT=0.5 .venv/bin/python tools/export_deploy_onnx.py \
    "logs/$TAG/last.pt" "$O/$TAG/${TAG}_deploy.onnx" || RC=$?
  ( nohup bash /workspace/party_mimic_F/scripts/f1_ucloud_eval_fix2.sh "$TAG" "$O/$TAG" > "$O/$TAG/eval.log" 2>&1 & )
fi
echo "$TAG rc=$RC $(date)" >> "$O/status.txt"
