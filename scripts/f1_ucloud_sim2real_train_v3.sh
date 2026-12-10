#!/bin/bash
# ucloud training for the two remaining gap routes (2026-12-11):
#   1) dr_v3    = dr_v1 + torso payload mass x fore-aft position (<=6 kg, +-0.21 m on
#                 lumbar_pitch_link => whole-body CoM ~+-3.3 cm), ankle x0.5, 12k it.
#   2) dr_v3_mid= the same with <=2.6 kg (~+-1.6 cm) as a dose control, ankle x0.5, 12k it.
#   3) dr_v1_delay = dr_v1 + 0/1-step observation delay (hold prob 0.5), ankle x0.5, 12k it,
#                 trained with PM_F1_EAGER_COLLECT=1 (stateful chain; no collection CUDA graph).
# Each run prints its DR_SUMMARY at import (captured in the job log) and writes <tag>_dr_summary.json.
set -uo pipefail
cd /workspace/PartyMimic
export PYTHONPATH=/workspace/PartyMimic/src
OUT=/root/ucloud-tmp/sim2real_out_v3
mkdir -p "$OUT"

rm -rf src/partymimic/f1
cp -r /workspace/party_mimic_F/src/partymimic/f1 src/partymimic/f1
cp /workspace/party_mimic_F/assets/f1/f1_party.xml assets/f1/f1_party.xml
cp /workspace/party_mimic_F/assets/f1/f1_party_vis.xml assets/f1/f1_party_vis.xml 2>/dev/null || true
.venv/bin/python /workspace/party_mimic_F/tools/patch_partymimic.py /workspace/PartyMimic

run() {
  local TAG="$1" PROFILE="$2" MULT="$3" EAGER="$4" RC=0
  echo "=== train $TAG ($PROFILE, ankle x$MULT, eager=$EAGER) ==="
  PM_F1_DR_PROFILE="$PROFILE" PM_F1_ANKLE_SCALE_MULT="$MULT" PM_F1_EAGER_COLLECT="$EAGER" \
    .venv/bin/python -u -m partymimic.train --robot f1 --log_dir "logs/$TAG" --seed 0 \
    --iterations 12000 --num_envs 4096 --motion_dir /workspace/party_mimic_F/data/motions/f1 \
    --ckpt_every 2000 --log_every 50 2>&1 | tee "$OUT/${TAG}_train.log" | tail -4 || RC=$?
  echo "=== train $TAG rc=$RC ==="
  if [ -f "logs/$TAG/last.pt" ]; then
    PM_F1_DR_PROFILE="$PROFILE" PM_F1_ANKLE_SCALE_MULT="$MULT" .venv/bin/python tools/export_onnx.py --robot f1 \
      --ckpt "logs/$TAG/last.pt" \
      --motion /workspace/party_mimic_F/data/testsets/f1_deploy_select/dance2_subject4_6300_6450.npz \
      --out "$OUT/${TAG}_baked.onnx" 2>&1 | tail -2 || RC=$?
    cp "logs/$TAG/train_log.csv" "$OUT/${TAG}_train_log.csv" 2>/dev/null || true
    cp "logs/$TAG/last.pt" "$OUT/${TAG}_last.pt" 2>/dev/null || true
  fi
  echo "$TAG rc=$RC" >> "$OUT/status.txt"
}

run f1_dance_dr_v3_a50_s0_ucloud dr_v3 0.5 0
run f1_dance_dr_v3_mid_a50_s0_ucloud dr_v3_mid 0.5 0
run f1_dance_dr_v1_delay_a50_s0_ucloud dr_v1_delay 0.5 1

# deploy ONNX for the dr_v3 candidate and the delay candidate; baked for the deploy reference
for TAG in f1_dance_dr_v3_a50_s0_ucloud f1_dance_dr_v1_delay_a50_s0_ucloud; do
  case "$TAG" in *dr_v3_a50*) PROFILE=dr_v3;; *) PROFILE=dr_v1_delay;; esac
  if [ -f "$OUT/${TAG}_last.pt" ]; then
    PM_F1_DR_PROFILE="$PROFILE" PM_F1_ANKLE_SCALE_MULT=0.5 .venv/bin/python tools/export_deploy_onnx.py \
      "$OUT/${TAG}_last.pt" "$OUT/${TAG}_deploy.onnx" 2>&1 | tail -2 || true
    PM_F1_DR_PROFILE="$PROFILE" PM_F1_ANKLE_SCALE_MULT=0.5 .venv/bin/python tools/export_onnx.py --robot f1 \
      --ckpt "$OUT/${TAG}_last.pt" \
      --motion /workspace/party_mimic_F/data/motions/f1/dance1_subject3_255_706.npz \
      --out "$OUT/${TAG}_dance1.onnx" 2>&1 | tail -2 || true
  fi
done
echo ALL_DONE >> "$OUT/status.txt"
