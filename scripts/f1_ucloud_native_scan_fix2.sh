#!/bin/bash
# Native-stack (mjlab / MuJoCo-Warp, the training physics) perturbed replays of one checkpoint on the selected dance:
# the pitch zero-offset scan, observation-noise probes and the wood-floor friction scan of tools/f1_native_replay_fix2.py.
# The CPU MuJoCo replay (tools/f1_sim2real_metrics.py) falls under persistent observation perturbations that this
# stack tolerates (see docs/sim2sim_report.md §13), so the perturbation response is reported from both stacks.
# usage: bash scripts/f1_ucloud_native_scan_fix2.sh <TAG> <last.pt> [profile=dr_v1] [ankle_mult=0.5] [clip=selected]
set -uo pipefail
TAG="$1"; CKPT="$2"; PROFILE="${3:-dr_v1}"; MULT="${4:-0.5}"
case "${5:-selected}" in
  selected) MOTION=/workspace/party_mimic_F/data/testsets/f1_deploy_select/dance2_subject4_6300_6450.npz;;
  dance1) MOTION=/workspace/party_mimic_F/data/testsets/f1_dance_accept/dance1_subject3_255_706.npz;;
  *) MOTION="$5";;
esac
O=/root/ucloud-tmp/fix2/native
mkdir -p "$O"
cd /workspace/PartyMimic
export PYTHONPATH=src
export MUJOCO_GL="${MUJOCO_GL:-disable}"  # no rendering here; EGL initialisation is flaky on this host (import of mujoco)
run() { # name extra...
  local NAME="$1"; shift
  [ -f "$O/${TAG}__$NAME.json" ] && return 0
  PM_F1_DR_PROFILE="$PROFILE" PM_F1_ANKLE_SCALE_MULT="$MULT" PM_F1_TILT_IN_OBS=1 .venv/bin/python \
    /workspace/party_mimic_F/tools/f1_native_replay_fix2.py --motion "$MOTION" --ckpt "$CKPT" \
    --out "$O/${TAG}__$NAME.npz" "$@" > "$O/${TAG}__$NAME.log" 2>&1 || echo "FAILED ${TAG}__$NAME"
  echo "$TAG $NAME $(grep -h '^{' "$O/${TAG}__$NAME.log" | tail -1 | cut -c1-200)"
}
run nom
for D in -2.0 -1.0 -0.5 -0.25 0.25 0.5 1.0 2.0; do run "pitch$D" --tilt_pitch_deg "$D"; done
for S in 0 1 2; do run "noise_s$S" --noise --seed "$S"; done
for MU in 0.4 0.3; do run "fric$MU" --friction "$MU"; done
for C in 0.56 1.5 2.6 3.2; do run "com$C" --com_offset_cm "$(awk -v c="$C" 'BEGIN{printf "%.3f", -c/0.1879}')"; done
echo "NATIVE_SCAN_DONE $TAG $(date)"
