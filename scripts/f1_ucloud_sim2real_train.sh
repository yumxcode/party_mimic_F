#!/bin/bash
# ucloud training + export for the F1 sim2real experiment (gradmotion unavailable, 2026-12-10).
# Two 12k-iteration / 4096-env / seed-0 runs on the 49-clip v6 dance library:
#   f1_dance_dr_v1_s0_ucloud     : dr_v1, ankle action_scale x1.0 (deployed baseline scale)
#   f1_dance_dr_v1_a50_s0_ucloud : dr_v1, ankle action_scale x0.5
# Each run exports the baked ONNX and the deploy ONNX (external reference) for the selected clip
# data/testsets/f1_deploy_select/dance2_subject4_6300_6450.npz, plus train_log.csv and last.pt.
set -uo pipefail
cd /workspace/PartyMimic
export PYTHONPATH=/workspace/PartyMimic/src
OUT=/root/ucloud-tmp/sim2real_out
mkdir -p "$OUT"

# the F1 entity / assets come from the repo copy (the training stack itself is the 8ee9894 clone)
rm -rf src/partymimic/f1
cp -r /workspace/party_mimic_F/src/partymimic/f1 src/partymimic/f1
cp /workspace/party_mimic_F/assets/f1/f1_party.xml assets/f1/f1_party.xml
cp /workspace/party_mimic_F/assets/f1/f1_party_vis.xml assets/f1/f1_party_vis.xml 2>/dev/null || true
.venv/bin/python /workspace/party_mimic_F/tools/patch_partymimic.py /workspace/PartyMimic

run() {
  local TAG="$1" MULT="$2" RC=0
  echo "=== train $TAG (ankle action_scale x$MULT) ==="
  PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT="$MULT" .venv/bin/python -u -m partymimic.train \
    --robot f1 --log_dir "logs/$TAG" --seed 0 --iterations 12000 --num_envs 4096 \
    --motion_dir /workspace/party_mimic_F/data/motions/f1 --ckpt_every 2000 --log_every 50 || RC=$?
  echo "=== train $TAG rc=$RC ==="
  if [ -f "logs/$TAG/last.pt" ]; then
    PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT="$MULT" .venv/bin/python tools/export_onnx.py --robot f1 \
      --ckpt "logs/$TAG/last.pt" \
      --motion /workspace/party_mimic_F/data/testsets/f1_deploy_select/dance2_subject4_6300_6450.npz \
      --out "$OUT/${TAG}_baked.onnx" || RC=$?
    PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT="$MULT" .venv/bin/python tools/export_deploy_onnx.py \
      "logs/$TAG/last.pt" "$OUT/${TAG}_deploy.onnx" || RC=$?
    cp "logs/$TAG/train_log.csv" "$OUT/${TAG}_train_log.csv" 2>/dev/null || true
    cp "logs/$TAG/last.pt" "$OUT/${TAG}_last.pt" 2>/dev/null || true
  fi
  echo "$TAG rc=$RC" >> "$OUT/status.txt"
}

run f1_dance_dr_v1_s0_ucloud 1.0
run f1_dance_dr_v1_a50_s0_ucloud 0.5
echo ALL_DONE >> "$OUT/status.txt"
