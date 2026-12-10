#!/bin/bash
# Whole-body CoM_x equivalent com_lean sweep on ucloud (2026-12-10).
# The com_lean body_ipos offset is applied to com_body (lumbar_pitch_link, 6.057 kg / 32.22 kg = 18.8 %),
# so a local -3 cm is only -0.56 cm whole-body. This sweep converts requested WHOLE-BODY CoM shifts
# (0.56 / 1.5 / 2.6 / 3.2 cm, covering the user's +2.6..3.2 cm) to local offsets with
# local = whole_body / 0.1879, for three policies x two clips.
set -uo pipefail
cd /workspace/party_mimic_F
OUT=/root/ucloud-tmp/f1_sim2real
mkdir -p "$OUT"
P=/workspace/PartyMimic/.venv/bin/python

run() { # policy clip onnx mult cm
  local POL="$1" CLIP="$2" ONNX="$3" MULT="$4" CM="$5"
  echo "=== $POL $CLIP whole-body ${CM} cm ==="
  $P tools/f1_sim2real_metrics.py --onnx "$ONNX" --condition com_lean --com_whole_body_cm "$CM" \
     --seed 0 --ankle_scale_mult "$MULT" --out_json "$OUT/sweep_${POL}_${CLIP}_${CM}.json" 2>&1 | tail -3
}

for CM in 0.56 1.5 2.6 3.2; do
  run old    sel    /root/ucloud-tmp/old_baked.onnx 1.0 "$CM"
  run old    dance1 /root/ucloud-tmp/old_dance1.onnx 1.0 "$CM"
  run dr1.0  sel    /root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_s0_ucloud_baked.onnx 1.0 "$CM"
  run dr1.0  dance1 /root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_s0_ucloud_dance1.onnx 1.0 "$CM"
  run dr0.5  sel    /root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_a50_s0_ucloud_baked.onnx 0.5 "$CM"
  run dr0.5  dance1 /root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_a50_s0_ucloud_dance1.onnx 0.5 "$CM"
done
ls -lh "$OUT"/sweep_*.json
