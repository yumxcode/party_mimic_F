#!/bin/bash
# sim2real fix #2 - gait / slip arms on ucloud (audit round 2): dr_v1 + ankle action_scale x0.5 + ONLY one of the two
# terms that target the structure of the stance-foot slip found by tools/f1_slip_decomp.py
# (82-88 % of the force-weighted slip = the robot's foot drags on the ground while the reference foot is in mid-swing):
#   td1 / td2  : touchdown-slip term only  (tools/patch_partymimic_fix2.py patch_reward_terms_v3):
#                horizontal speed of a foot still up while the reference has it down now / next frame;
#                w = -1.0 / -4.0 at v0 0.3 m/s  (its target class is only 3-6 % of the slip: a tested negative control)
#   sc1 / sc2  : swing-clearance term only (patch_reward_terms_v4): the foot must be above 8 cm while the reference
#                foot swings; w = -1.0 / -4.0
# usage: bash scripts/f1_ucloud_fix2_td.sh smoke <arm> | train <arm> [tag]     (env SEED=0, PM_HOOK_FILE, SMOKE_ENVS=512)
set -uo pipefail
M=/workspace/PartyMimic
cd $M
export PYTHONPATH=/workspace/PartyMimic/src
export OMP_NUM_THREADS=4
L=/root/ucloud-tmp/fix2; O=$L/train; R=/workspace/party_mimic_F
mkdir -p "$O"
MODE="${1:-train}"; ARM="${2:-td1}"; SEED="${SEED:-0}"
W_TD=0; W_SC=0; Z_SC=0.08
case "$ARM" in
  td1) W_TD=-1.0;;
  td2) W_TD=-4.0;;
  sc1) W_SC=-1.0;;
  sc2) W_SC=-4.0;;
  *) echo "unknown arm $ARM"; exit 2;;
esac
TAG="${3:-f1_dance_dr_v1_${ARM}_a50_s${SEED}_ucloud}"
IT=12000; ENVS=4096; HOOK="100,2000,6000,11999"
if [ "$MODE" = smoke ]; then IT=60; ENVS="${SMOKE_ENVS:-512}"; HOOK="20,40,59"; TAG=f1_fix2_smoke_${ARM}; fi
HOOKFILE="${PM_HOOK_FILE:-$R/scripts/f1_fix2_hook.py}"

rm -rf src/partymimic/f1
cp -r $R/src/partymimic/f1 src/partymimic/f1
cp $R/assets/f1/f1_party.xml assets/f1/f1_party.xml
cp $R/assets/f1/f1_party_vis.xml assets/f1/f1_party_vis.xml 2>/dev/null || true
.venv/bin/python $R/tools/patch_partymimic.py /workspace/PartyMimic > /dev/null
.venv/bin/python $R/tools/patch_partymimic_fix2.py /workspace/PartyMimic | tail -5
RC=0
echo "=== arm $ARM $TAG: w_td_slip=$W_TD (v0 0.3) w_swing_clear=$W_SC (z $Z_SC) it=$IT envs=$ENVS seed=$SEED hook=$HOOKFILE $(date) ==="
rm -rf "logs/$TAG"
PM_HOOK="$HOOKFILE" PM_HOOK_AT="$HOOK" PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=0 \
PM_F1_W_ROOT_XY=0 PM_F1_ROOT_XY_STD=0.05 PM_F1_W_ROOT_VXY=0 PM_F1_W_FOOT_SLIP=0 PM_F1_FOOT_SLIP_V0=0 \
PM_F1_W_TD_SLIP="$W_TD" PM_F1_TD_SLIP_V0=0.3 PM_F1_W_SWING_CLEAR="$W_SC" PM_F1_SWING_CLEAR_Z="$Z_SC" \
  .venv/bin/python -u -m partymimic.train --robot f1 --log_dir "logs/$TAG" --seed "$SEED" --iterations "$IT" \
    --num_envs "$ENVS" --motion_dir $R/data/motions/f1 --ckpt_every 2000 --log_every 50 || RC=$?
echo "=== train $TAG rc=$RC $(date) ==="
if [ "$IT" -ge 12000 ]; then
  mkdir -p "$O/$TAG"
  cp logs/$TAG/train_log.csv logs/$TAG/args.json "$O/$TAG/" 2>/dev/null
  cp logs/$TAG/last.pt logs/$TAG/ckpt_*.pt "$O/$TAG/" 2>/dev/null
  if [ -f "logs/$TAG/last.pt" ]; then
    PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT=0.5 .venv/bin/python tools/export_deploy_onnx.py \
      "logs/$TAG/last.pt" "$O/$TAG/${TAG}_deploy.onnx" || RC=$?
    ( cd $M && nohup bash $R/scripts/f1_ucloud_eval_fix2.sh "$TAG" "$O/$TAG" > "$O/$TAG/eval.log" 2>&1 & )
  fi
  echo "$TAG rc=$RC $(date)" >> "$O/status.txt"
fi
