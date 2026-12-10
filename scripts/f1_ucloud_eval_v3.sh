#!/bin/bash
# Evaluation of the dr_v3 torso-payload and dr_v1_delay policies on ucloud (2026-12-11).
# - nominal on the selected clip for dr_v3, dr_v3_mid, dr_v1_delay
# - nominal on the deploy reference dance1_subject3_255_706 for old (existing), dr_v1 x0.5, dr_v3
# - whole-body CoM sweep 0.56/1.5/2.6/3.2 cm for dr_v3 and dr_v3_mid (selected + dance1)
# - multi-flight clips nominal + real_proxy for dr_v3
# - real_proxy obs_delay 0/1, seeds 0/1 for dr_v1_delay and the current dr_v1 x0.5
set -uo pipefail
cd /workspace/PartyMimic
export PYTHONPATH=/workspace/PartyMimic/src
OUT=/root/ucloud-tmp/sim2real_out_v3
JSON=/root/ucloud-tmp/f1_sim2real
P=/workspace/PartyMimic/.venv/bin/python
M=/workspace/party_mimic_F/tools/f1_sim2real_metrics.py
mkdir -p "$JSON"

bake() { # ckpt profile mult clip out
  PM_F1_DR_PROFILE="$2" PM_F1_ANKLE_SCALE_MULT="$3" $P tools/export_onnx.py --robot f1 \
    --ckpt "$1" --motion "/workspace/party_mimic_F/data/motions/f1/$4.npz" --out "$5" 2>&1 | tail -2
}
bake "$OUT/f1_dance_dr_v3_a50_s0_ucloud_last.pt" dr_v3 0.5 dance1_subject3_255_706 "$OUT/v3_a50_dance1.onnx"
bake "$OUT/f1_dance_dr_v3_mid_a50_s0_ucloud_last.pt" dr_v3_mid 0.5 dance1_subject3_255_706 "$OUT/v3_mid_dance1.onnx"
bake "$OUT/f1_dance_dr_v1_delay_a50_s0_ucloud_last.pt" dr_v1_delay 0.5 dance1_subject3_255_706 "$OUT/v3_delay_dance1.onnx"
bake /root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_a50_s0_ucloud_last.pt dr_v1 0.5 dance1_subject3_255_706 "$OUT/v3_dr1_dance1.onnx"
for CLIP in dance2_subject3_1305_1395 dance2_subject3_2655_2745 dance2_subject3_2610_2700; do
  bake "$OUT/f1_dance_dr_v3_a50_s0_ucloud_last.pt" dr_v3 0.5 "$CLIP" "$OUT/v3_a50_${CLIP}.onnx"
done

run() { # onnx mult cond out extra...
  local ONNX="$1" MULT="$2" COND="$3" OUTJ="$4"; shift 4
  ( cd /workspace/party_mimic_F && $P "$M" --onnx "$ONNX" --condition "$COND" --seed 0 \
      --ankle_scale_mult "$MULT" --out_json "$JSON/$OUTJ" "$@" ) 2>&1 | tail -2
}

# nominal selected
run "$OUT/f1_dance_dr_v3_a50_s0_ucloud_baked.onnx" 0.5 nominal v3_dr0.5_nominal.json
run "$OUT/f1_dance_dr_v3_mid_a50_s0_ucloud_baked.onnx" 0.5 nominal v3_mid_nominal.json
run "$OUT/f1_dance_dr_v1_delay_a50_s0_ucloud_baked.onnx" 0.5 nominal v3_delay_nominal.json

# dance1 nominal old / dr_v1 x0.5 / dr_v3 / dr_v3_mid / dr_v1_delay
run "$OUT/v3_dr1_dance1.onnx" 0.5 nominal v3_dr1_dance1_nominal.json
run "$OUT/v3_a50_dance1.onnx" 0.5 nominal v3_dr0.5_dance1_nominal.json
run "$OUT/v3_mid_dance1.onnx" 0.5 nominal v3_mid_dance1_nominal.json
run "$OUT/v3_delay_dance1.onnx" 0.5 nominal v3_delay_dance1_nominal.json

# whole-body CoM sweep
for CM in 0.56 1.5 2.6 3.2; do
  for CLIP in sel dance1; do
    if [ "$CLIP" = sel ]; then A50="$OUT/f1_dance_dr_v3_a50_s0_ucloud_baked.onnx"; MID="$OUT/f1_dance_dr_v3_mid_a50_s0_ucloud_baked.onnx"; else A50="$OUT/v3_a50_dance1.onnx"; MID="$OUT/v3_mid_dance1.onnx"; fi
    run "$A50" 0.5 com_lean "v3_sweep_dr0.5_${CLIP}_${CM}.json" --com_whole_body_cm "$CM"
    run "$MID" 0.5 com_lean "v3_sweep_mid_${CLIP}_${CM}.json" --com_whole_body_cm "$CM"
  done
done

# multi-flight for dr_v3
for CLIP in dance2_subject3_1305_1395 dance2_subject3_2655_2745 dance2_subject3_2610_2700; do
  for COND in nominal real_proxy; do
    run "$OUT/v3_a50_${CLIP}.onnx" 0.5 "$COND" "v3_multi_dr0.5_${CLIP}_${COND}.json"
  done
done

# real_proxy obs_delay 0/1 x seeds 0/1 for dr_v1_delay and dr_v1 x0.5
for SPEC in "delay $OUT/f1_dance_dr_v1_delay_a50_s0_ucloud_baked.onnx" "dr0.5 /root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_a50_s0_ucloud_baked.onnx"; do
  set -- $SPEC
  POL="$1"; ONNX="$2"
  for D in 0 1; do
    for SEED in 0 1; do
      run "$ONNX" 0.5 real_proxy "v3_real_proxy_${POL}_d${D}_s${SEED}.json" --obs_delay "$D" --seed "$SEED"
    done
  done
done
ls -lh "$JSON"/v3_*.json
