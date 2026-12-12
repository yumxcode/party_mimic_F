#!/bin/bash
# sim2real fix #2 - CPU analyses for the audit (no GPU):
#  1) slip decomposition of the old package / D / FT2 replays by reference state and stance age (tools/f1_slip_decomp.py)
#  2) v6b (the package that leaned on the real robot at f=150..225 of dance1_subject3_255_706) and the A22 package on
#     dance1 with the fixed tool v2.1: nominal + pitch-offset / CoM scans, per-frame npz, window statistics
#     (tools/f1_window_stats.py)
set -uo pipefail
cd /workspace/party_mimic_F
P=/workspace/PartyMimic/.venv/bin/python; L=/root/ucloud-tmp/fix2; export MUJOCO_GL=disable
echo "== 1) slip decomposition"
$P tools/f1_slip_decomp.py $L/eval/old__nominal.npz $L/eval/old__fric0.4.npz \
  $L/eval/f1_dance_drlite_a50_s0_ucloud__nominal.npz $L/eval/f1_dance_drlite_k1_t1ft_a50_s0_ucloud__nominal.npz \
  --json $L/slip_decomp.json 2>&1 | tail -40
echo "== 2) dance1 replays"
O=$L/eval_v6b_win; mkdir -p $O
V6=/root/ucloud-tmp/old_dance1.onnx; D5=/root/ucloud-tmp/sim2real_out/f1_dance_dr_v1_a50_s0_ucloud_dance1.onnx
ls -la $V6 $D5 | awk '{print $5, $9}'
run() { # tag onnx mult name [tool args...]
  local TAG=$1 ONNX=$2 MULT=$3 NAME=$4; shift 4
  [ -f "$O/${TAG}__${NAME}.npz" ] && return 0
  $P tools/f1_sim2real_metrics.py --onnx "$ONNX" --ankle_scale_mult $MULT --label $TAG \
     --out_json "$O/${TAG}__${NAME}.json" --out_npz "$O/${TAG}__${NAME}.npz" --debug_slip "$@" > "$O/${TAG}__${NAME}.log" 2>&1 \
     || echo "FAILED ${TAG}__${NAME}"
}
for spec in "v6b $V6 1.0" "dr05 $D5 0.5"; do
  set -- $spec; TAG=$1; ONNX=$2; MULT=$3
  run $TAG $ONNX $MULT nominal --condition nominal &
  run $TAG $ONNX $MULT pitch+0.5 --condition pitch_bias --pitch_bias_deg 0.5 &
  run $TAG $ONNX $MULT pitch+1.0 --condition pitch_bias --pitch_bias_deg 1.0 &
  run $TAG $ONNX $MULT pitch+2.0 --condition pitch_bias --pitch_bias_deg 2.0 &
  wait
  run $TAG $ONNX $MULT pitch+3.0 --condition pitch_bias --pitch_bias_deg 3.0 &
  run $TAG $ONNX $MULT pitch-2.0 --condition pitch_bias --pitch_bias_deg -2.0 &
  run $TAG $ONNX $MULT com2.6 --condition com_lean --com_whole_body_cm 2.6 &
  run $TAG $ONNX $MULT com3.2 --condition com_lean --com_whole_body_cm 3.2 &
  wait
  run $TAG $ONNX $MULT com4.5 --condition com_lean --com_whole_body_cm 4.5 &
  run $TAG $ONNX $MULT com6.0 --condition com_lean --com_whole_body_cm 6.0 &
  run $TAG $ONNX $MULT real_proxy_s0 --condition real_proxy --seed 0 &
  run $TAG $ONNX $MULT noise_s0 --condition noise --seed 0 &
  wait
done
ls $O/*.json | wc -l
$P tools/f1_window_stats.py --window 150 225 $O/v6b__*.npz --json $L/v6b_window.json
$P tools/f1_window_stats.py --window 150 225 $O/dr05__*.npz --json $L/dr05_window.json
$P -c "
import json, glob
for f in sorted(glob.glob('$O/*.json')):
    d = json.load(open(f))
    v2 = d.get('v2') or dict(); dr = v2.get('drift_robot') or dict()
    print(f.split('/')[-1][:30], 'ok' if d['success'] else 'FELL@' + str(d.get('fell_at')), 'je %.4f' % d['joint_err_rad'],
          'drift %.1f' % dr.get('end_norm_cm', float('nan')), 'vb %+.2f' % dr.get('vel_bias_fwd_cms', float('nan')))
"
echo "WINDOW_DONE $(date)"
