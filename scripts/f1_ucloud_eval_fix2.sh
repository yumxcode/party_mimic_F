#!/bin/bash
# sim2sim evaluation of one deploy ONNX for sim2real fix #2 (ucloud CPU MuJoCo, tools/f1_sim2real_metrics.py v2):
#   nominal (+ slip-velocity self-check), pitch zero-offset scan, wood-floor friction scan, backward-CoM sweep,
#   real_proxy, the previous deploy reference dance1_subject3_255_706, the deploy-graph replay check (selected clip)
#   and - in mode "full" - the pre-registered A1-A5 gates (tools/f1_acceptance.py --deploy_onnx).
# JSON: /root/ucloud-tmp/fix2/eval/<TAG>__<name>.json (existing results are kept; delete them to re-run).
# usage: bash scripts/f1_ucloud_eval_fix2.sh <TAG> <dir with <TAG>_deploy.onnx> [full|quick] [deploy.onnx path]
set -uo pipefail
cd /workspace/party_mimic_F
P=/workspace/PartyMimic/.venv/bin/python
TAG="$1"; DIR="$2"; MODE="${3:-full}"; DEP="${4:-$DIR/${TAG}_deploy.onnx}"
J=/root/ucloud-tmp/fix2/eval
mkdir -p "$J"
MOTION=data/testsets/f1_deploy_select/dance2_subject4_6300_6450.npz
D1=data/testsets/f1_dance_accept/dance1_subject3_255_706.npz
export OMP_NUM_THREADS=2

run() { # name motion extra...
  local NAME="$1" MOTION_F="$2"; shift 2
  [ -f "$J/${TAG}__$NAME.json" ] && return 0
  $P tools/f1_sim2real_metrics.py --deploy_onnx "$DEP" --motion "$MOTION_F" --ankle_scale_mult 0.5 --label "$TAG" \
    --out_json "$J/${TAG}__$NAME.json" "$@" > "$J/${TAG}__$NAME.log" 2>&1 || echo "FAILED ${TAG}__$NAME"
}

echo "eval $TAG: $DEP"
( # stream A: selected clip, pitch + friction
run nominal "$MOTION" --condition nominal --debug_slip --out_npz "$J/${TAG}__nominal.npz"
for D in -2.0 -1.0 -0.5 -0.25 -0.1 -0.05 -0.02 0.02 0.05 0.1 0.25 0.5 1.0 2.0; do
  EXTRA=""; case "$D" in -0.5|-0.1) EXTRA="--out_npz $J/${TAG}__pitch$D.npz";; esac
  run "pitch$D" "$MOTION" --condition pitch_bias --pitch_bias_deg "$D" $EXTRA
done
for MU in 0.7 0.6 0.5 0.4 0.3; do
  EXTRA=""; case "$MU" in 0.4) EXTRA="--out_npz $J/${TAG}__fric$MU.npz";; esac
  run "fric$MU" "$MOTION" --condition friction --friction "$MU" --debug_slip $EXTRA
done
) &
( # stream B: backward CoM + real_proxy
for CM in 0.56 1.5 2.6 3.2; do run "com$CM" "$MOTION" --condition com_lean --com_whole_body_cm "$CM"; done
for S in 0 1; do run "real_proxy_s$S" "$MOTION" --condition real_proxy --seed "$S"; done
for S in 0 1 2; do run "noise_s$S" "$MOTION" --condition noise --seed "$S"; done
for R in 1e-4 1e-3; do for S in 0 1; do run "reset${R}_s$S" "$MOTION" --condition nominal --reset_joint_noise "$R" --seed "$S"; done; done
) &
( # stream C: previous deploy reference (15 s)
run d1_nominal "$D1" --condition nominal --debug_slip --out_npz "$J/${TAG}__d1_nominal.npz"
for D in -1.0 -0.5 -0.25 0.25 0.5 1.0; do run "d1_pitch$D" "$D1" --condition pitch_bias --pitch_bias_deg "$D"; done
for MU in 0.6 0.4; do run "d1_fric$MU" "$D1" --condition friction --friction "$MU"; done
run d1_com2.6 "$D1" --condition com_lean --com_whole_body_cm 2.6
run d1_real_proxy_s0 "$D1" --condition real_proxy --seed 0
) &
wait
if [ ! -f "$J/${TAG}__deploy_check.json" ]; then
  $P tools/f1_deploy_check.py --onnx "$DEP" --motion "$MOTION" --ankle_scale_mult 0.5 \
    --out "$J/${TAG}__deploy_check.npz" --json "$J/${TAG}__deploy_check.json" > "$J/${TAG}__deploy_check.log" 2>&1 \
    || echo "FAILED ${TAG}__deploy_check"
fi
if [ "$MODE" = "full" ] && [ ! -f "$J/${TAG}__acceptance/acceptance.json" ]; then
  $P tools/f1_acceptance.py --deploy_onnx "$DEP" --ankle_scale_mult 0.5 --tag "$TAG" \
    --out "$J/${TAG}__acceptance" > "$J/${TAG}__acceptance.log" 2>&1
  echo "acceptance rc=$?" >> "$J/${TAG}__acceptance.log"
fi
ls "$J"/${TAG}__*.json 2>/dev/null | wc -l
echo "EVAL_DONE $TAG $(date)"
