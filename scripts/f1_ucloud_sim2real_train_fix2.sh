#!/bin/bash
# ucloud training + export for F1 sim2real fix #2 (2026-12-11). Single-variable arms on the 49-clip v6 dance library,
# 12k it / 4096 envs / seed 0, ankle action_scale x0.5 (the deployed scale), upstream PartyMimic 8ee9894.
# Control: the A22 delivery f1_dance_dr_v1_a50_s0_ucloud (dr_v1, no reward terms, IMU tilt DR not in the observation).
# Reward presets (tools/patch_partymimic_fix2.py; w_xy / std_xy = root-position kernel, w_vxy = root horizontal velocity
# error penalty, w_slip / v0 = stance-foot slip penalty):
#   L1 L2 L3 : first scan   w_xy 0.25 / 0.5 / 1.0 at std 0.05 m, w_slip -1 / -2 / -4 (unnormalized), no w_vxy
#   r2a r2b  : second scan  std 0.15 m, w_xy 0.25 / 0.5, w_vxy -2 / -5, w_slip -0.25 / -0.5 at v0 = 0.1 m/s
# DR profiles: dr_v1 (A22), dr_v1_lite (reduced eccentric DR). tilt = PM_F1_TILT_IN_OBS (IMU tilt / gyro-bias DR in
# the policy observation). Tag: f1_dance_<dr_v1|drlite>[_<level>]_a50_s0_ucloud[_tilt].
# usage: bash scripts/f1_ucloud_sim2real_train_fix2.sh chainA | d | t0 | r2a [tilt] [profile] | r2b [tilt] [profile] |
#        arm <profile> <level|none> <tilt 0|1> [iters] [envs] [tag]
set -uo pipefail
cd /workspace/PartyMimic
export PYTHONPATH=/workspace/PartyMimic/src
export OMP_NUM_THREADS=4
OUT=/root/ucloud-tmp/fix2/train
mkdir -p "$OUT"
M=/workspace/party_mimic_F

# the F1 entity / assets come from the repo copy (the training stack itself is the 8ee9894 clone)
rm -rf src/partymimic/f1
cp -r $M/src/partymimic/f1 src/partymimic/f1
cp $M/assets/f1/f1_party.xml assets/f1/f1_party.xml
cp $M/assets/f1/f1_party_vis.xml assets/f1/f1_party_vis.xml 2>/dev/null || true
.venv/bin/python $M/tools/patch_partymimic.py /workspace/PartyMimic
.venv/bin/python $M/tools/patch_partymimic_fix2.py /workspace/PartyMimic
grep -c "F1" src/partymimic/mdp.py

prefix_of() { case "$1" in dr_v1_lite) echo drlite;; *) echo "$1";; esac; }
level_env() { # LEVEL -> WXY WSLIP XYSTD WVXY SLIPV0
  WXY=0; WSLIP=0; XYSTD=0.05; WVXY=0; SLIPV0=0; WTDSLIP=0
  case "$1" in
    L1) WXY=0.25; WSLIP=-1.0;;
    L2) WXY=0.5; WSLIP=-2.0;;
    L3) WXY=1.0; WSLIP=-4.0;;
    r2a) WXY=0.25; WSLIP=-0.25; XYSTD=0.15; WVXY=-2; SLIPV0=0.1;;
    r2b) WXY=0.5; WSLIP=-0.5; XYSTD=0.15; WVXY=-5; SLIPV0=0.1;;
    # kernel-only levels (no velocity term, no slip term): the half / full weight of the v1 position kernel
    k1) WXY=0.25; XYSTD=0.05;;
    k2) WXY=0.5; XYSTD=0.05;;
    # slip-only levels (normalised at v0 = 0.1 m/s; no position kernel, no velocity term): single-variable isolation
    # of the slip term of r2a (s1 = the r2a weight, ~1.5 % of the step reward; s2 = 4x)
    s1) WSLIP=-0.25; SLIPV0=0.1;;
    s2) WSLIP=-1.0; SLIPV0=0.1;;
    # touchdown-slip level: penalty on the horizontal speed of the foot in the first loaded substeps of a stance
    td1) WTDSLIP=-1.0;;
  esac; }

run() { # PROFILE LEVEL TILT ITERS ENVS HOOK_AT TAG_OVERRIDE   (SEED env var, default 0)
  local PROFILE="$1" LEVEL="$2" TILT="${3:-0}" ITERS="${4:-12000}" ENVS="${5:-4096}" HOOK_AT="${6:-100,2000,6000,11999}" TAGO="${7:-}"
  local TAG WXY WSLIP XYSTD WVXY SLIPV0 WTDSLIP RC=0 SEED="${SEED:-0}"
  level_env "$LEVEL"
  TAG="f1_dance_$(prefix_of "$PROFILE")$([ "$LEVEL" = none ] || echo "_$LEVEL")_a50_s0_ucloud$([ "$TILT" = 1 ] && echo _tilt)"
  [ -n "$TAGO" ] && TAG="$TAGO"
  echo "=== train $TAG: profile=$PROFILE level=$LEVEL w_xy=$WXY std_xy=$XYSTD w_vxy=$WVXY w_slip=$WSLIP v0=$SLIPV0 w_td_slip=$WTDSLIP tilt_in_obs=$TILT seed=$SEED it=$ITERS envs=$ENVS $(date) ==="
  rm -rf "logs/$TAG"
  PM_HOOK=$M/scripts/f1_fix2_hook.py PM_HOOK_AT="$HOOK_AT" PM_F1_DR_PROFILE="$PROFILE" PM_F1_ANKLE_SCALE_MULT=0.5 \
  PM_F1_TILT_IN_OBS="$TILT" PM_F1_W_ROOT_XY="$WXY" PM_F1_ROOT_XY_STD="$XYSTD" PM_F1_W_ROOT_VXY="$WVXY" \
  PM_F1_W_FOOT_SLIP="$WSLIP" PM_F1_FOOT_SLIP_V0="$SLIPV0" PM_F1_W_TD_SLIP="$WTDSLIP" \
    .venv/bin/python -u -m partymimic.train --robot f1 --log_dir "logs/$TAG" --seed "$SEED" --iterations "$ITERS" \
      --num_envs "$ENVS" --motion_dir $M/data/motions/f1 --ckpt_every 2000 --log_every 50 || RC=$?
  echo "=== train $TAG rc=$RC $(date) ==="
  mkdir -p "$OUT/$TAG"
  cp logs/$TAG/train_log.csv logs/$TAG/args.json "$OUT/$TAG/" 2>/dev/null
  cp logs/$TAG/last.pt logs/$TAG/ckpt_*.pt "$OUT/$TAG/" 2>/dev/null
  if [ -f "logs/$TAG/last.pt" ] && [ "$ITERS" -ge 12000 ]; then
    PM_F1_DR_PROFILE="$PROFILE" PM_F1_ANKLE_SCALE_MULT=0.5 .venv/bin/python tools/export_deploy_onnx.py \
      "logs/$TAG/last.pt" "$OUT/$TAG/${TAG}_deploy.onnx" || RC=$?
    ( cd $M && nohup bash scripts/f1_ucloud_eval_fix2.sh "$TAG" "$OUT/$TAG" > "$OUT/$TAG/eval.log" 2>&1 & )
  fi
  echo "$TAG rc=$RC $(date)" >> "$OUT/status.txt"
}

case "${1:-}" in
  smoke) run dr_v1 r2b 1 60 1024 "20,40,59" f1_fix2_smoke3;;
  chainA)
    run dr_v1_lite none 0
    run dr_v1 none 1 12000 4096 "100,2000,6000,11999" f1_dance_dr_v1_tilt_a50_s0_ucloud
    run dr_v1 r2a 0
    run dr_v1 r2b 0
    ;;
  d) run dr_v1_lite none 0;;
  t0) run dr_v1 none 1 12000 4096 "100,2000,6000,11999" f1_dance_dr_v1_tilt_a50_s0_ucloud;;
  r2a) run "${3:-dr_v1}" r2a "${2:-0}";;
  r2b) run "${3:-dr_v1}" r2b "${2:-0}";;
  arm) run "$2" "$3" "$4" "${5:-12000}" "${6:-4096}" "${7:-100,2000,6000,11999}" "${8:-}";;
  *) echo "usage: $0 chainA | d | t0 | r2a [tilt] [profile] | r2b [tilt] [profile] | arm <profile> <level|none> <tilt> [iters] [envs] [hook_at] [tag]"; exit 2;;
esac
echo "ALL_DONE $(date)" >> "$OUT/status.txt"
