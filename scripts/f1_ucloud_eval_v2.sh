#!/bin/bash
# Evaluation of the dr_v2 (whole-body CoM +-3.2 cm) policies on ucloud (2026-12-11).
# - nominal on the selected clip for dr_v2 x0.5 and x1.0
# - whole-body CoM sweep 0.56/1.5/2.6/3.2 cm on selected clip + deploy reference
# - multi-flight clips nominal + real_proxy for dr_v2 x0.5
# - real_proxy obs_delay 0/1 for dr_v2 x0.5
set -uo pipefail
cd /workspace/PartyMimic
export PYTHONPATH=/workspace/PartyMimic/src
OUT=/root/ucloud-tmp/sim2real_out_v2
JSON=/root/ucloud-tmp/f1_sim2real
P=/workspace/PartyMimic/.venv/bin/python
M=/workspace/party_mimic_F/tools/f1_sim2real_metrics.py
mkdir -p "$JSON"

bake() { # ckpt mult clip out
  PM_F1_DR_PROFILE=dr_v2 PM_F1_ANKLE_SCALE_MULT="$2" $P tools/export_onnx.py --robot f1 \
    --ckpt "$1" --motion "/workspace/party_mimic_F/data/motions/f1/$3.npz" --out "$4" 2>&1 | tail -2
}
bake "$OUT/f1_dance_dr_v2_a50_s0_ucloud_last.pt" 0.5 dance1_subject3_255_706 "$OUT/v2_a50_dance1.onnx"
bake "$OUT/f1_dance_dr_v2_s0_ucloud_last.pt" 1.0 dance1_subject3_255_706 "$OUT/v2_a10_dance1.onnx"
for CLIP in dance2_subject3_1305_1395 dance2_subject3_2655_2745 dance2_subject3_2610_2700; do
  bake "$OUT/f1_dance_dr_v2_a50_s0_ucloud_last.pt" 0.5 "$CLIP" "$OUT/v2_a50_${CLIP}.onnx"
done

run() { # onnx mult cond out extra...
  local ONNX="$1" MULT="$2" COND="$3" OUTJ="$4"; shift 4
  ( cd /workspace/party_mimic_F && $P "$M" --onnx "$ONNX" --condition "$COND" --seed 0 \
      --ankle_scale_mult "$MULT" --out_json "$JSON/$OUTJ" "$@" ) 2>&1 | tail -2
}

# nominal selected
run "$OUT/f1_dance_dr_v2_a50_s0_ucloud_baked.onnx" 0.5 nominal v2_dr0.5_nominal.json
run "$OUT/f1_dance_dr_v2_s0_ucloud_baked.onnx" 1.0 nominal v2_dr1.0_nominal.json

# whole-body CoM sweep
for CM in 0.56 1.5 2.6 3.2; do
  for CLIP in sel dance1; do
    if [ "$CLIP" = sel ]; then A50="$OUT/f1_dance_dr_v2_a50_s0_ucloud_baked.onnx"; A10="$OUT/f1_dance_dr_v2_s0_ucloud_baked.onnx"; else A50="$OUT/v2_a50_dance1.onnx"; A10="$OUT/v2_a10_dance1.onnx"; fi
    run "$A50" 0.5 com_lean "v2_sweep_dr0.5_${CLIP}_${CM}.json" --com_whole_body_cm "$CM"
    run "$A10" 1.0 com_lean "v2_sweep_dr1.0_${CLIP}_${CM}.json" --com_whole_body_cm "$CM"
  done
done

# multi-flight clips
for CLIP in dance2_subject3_1305_1395 dance2_subject3_2655_2745 dance2_subject3_2610_2700; do
  for COND in nominal real_proxy; do
    run "$OUT/v2_a50_${CLIP}.onnx" 0.5 "$COND" "v2_multi_dr0.5_${CLIP}_${COND}.json"
  done
done

# real_proxy obs_delay 0/1
for D in 0 1; do
  run "$OUT/f1_dance_dr_v2_a50_s0_ucloud_baked.onnx" 0.5 real_proxy "v2_real_proxy_d${D}_dr0.5.json" --obs_delay "$D"
done
ls -lh "$JSON"/v2_*.json
