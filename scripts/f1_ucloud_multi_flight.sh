#!/bin/bash
# Multi-flight clip validation for gap #1 (2026-12-10, ucloud).
# Clips from docs/dance_select.md with real flight: dance2_subject3_1305_1395 (35.6 %),
# dance2_subject3_2655_2745 (23.5 %), dance2_subject3_2610_2700 (12.1 %).
# Bake ONNX for old / DR x1.0 / DR x0.5 and run nominal + real_proxy; raw JSON -> eval/f1_sim2real/.
set -uo pipefail
cd /workspace/PartyMimic
export PYTHONPATH=/workspace/PartyMimic/src
OUT=/root/ucloud-tmp/multi_onnx
JSON=/root/ucloud-tmp/f1_sim2real
mkdir -p "$OUT" "$JSON"
P=/workspace/PartyMimic/.venv/bin/python
CLIPS="dance2_subject3_1305_1395 dance2_subject3_2655_2745 dance2_subject3_2610_2700"

bake() { # policy ckpt mult clip
  local POL="$1" CKPT="$2" MULT="$3" CLIP="$4"
  local ONNX="$OUT/${POL}_${CLIP}.onnx"
  if [ ! -f "$ONNX" ]; then
    PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT="$MULT" $P tools/export_onnx.py --robot f1 \
      --ckpt "$CKPT" --motion "/workspace/party_mimic_F/data/motions/f1/${CLIP}.npz" --out "$ONNX" 2>&1 | tail -2
  fi
  for COND in nominal real_proxy; do
    echo "=== $POL $CLIP $COND ==="
    ( cd /workspace/party_mimic_F && $P /workspace/party_mimic_F/tools/f1_sim2real_metrics.py --onnx "$ONNX" --condition "$COND" --seed 0 \
       --ankle_scale_mult "$MULT" --out_json "$JSON/multi_${POL}_${CLIP}_${COND}.json" ) 2>&1 | tail -3
  done
}

for CLIP in $CLIPS; do
  bake old    /root/ucloud-tmp/old_ckpt/f1_dance_v6b_s0_last.pt 1.0 "$CLIP"
  bake dr1.0  /root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_s0_ucloud_last.pt 1.0 "$CLIP"
  bake dr0.5  /root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_a50_s0_ucloud_last.pt 0.5 "$CLIP"
done
ls -lh "$JSON"/multi_*.json
