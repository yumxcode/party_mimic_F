#!/bin/bash
# Charleston F1 training watchdog for the ucloud RTX 4090 that hangs intermittently (CUB sort kernels and
# cuModuleLoadData stall for minutes at a time, then work again; see docs/charles_source_check.md and
# lab_notebook exp_2747a918). Strategy: probe the GPU with the failing kernel class, launch (or --resume) the
# A22-recipe training, kill the whole process group when train_log.csv stops growing, cool down, repeat.
# Training = exp_2747a918: 5af87ed A22 recipe (dr_v1, ankle x0.5, no reward terms, tilt not in obs), seed 0,
# 4096 envs, 12k it, v6 library + charleston.npz (1016 frames @ 50 Hz). Run on ucloud through remote_job_submit:
#   cd /root/ucloud-tmp/charles_r1 && bash scripts/f1_charleston_watchdog.sh [TAG] [ITERS]
# Outputs: pm/logs/<TAG>/{train_log.csv,last.pt,ckpt_*.pt,args.json}, <TAG>/watchdog.log, <TAG>/attempt_N.log,
#          train/<TAG>/<TAG>_deploy.onnx (exported once last.pt reaches ITERS).
set -u
M=/root/ucloud-tmp/charles_r1
TAG=${1:-charles_wd}
ITER=${2:-12000}
STALL_PRE=${STALL_PRE:-720}    # s without a new csv row before the first row of this attempt (module load, buffer warm-up)
STALL_RUN=${STALL_RUN:-240}    # s without a new csv row once this attempt is logging (normal: a row every ~10 s)
COOLDOWN=${COOLDOWN:-90}
MAX_HOURS=${MAX_HOURS:-20}
cd "$M/pm"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4
export PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=0
export PM_F1_W_ROOT_XY=0 PM_F1_ROOT_XY_STD=0.05 PM_F1_W_ROOT_VXY=0
export PM_F1_W_FOOT_SLIP=0 PM_F1_FOOT_SLIP_V0=0 PM_F1_W_TD_SLIP=0
export PM_HOOK="$M/scripts/f1_fix2_hook.py" PM_HOOK_AT=100,2000,6000,11999
LOG=$M/$TAG; mkdir -p "$LOG"
csv=$PWD/logs/$TAG/train_log.csv
rows() { [ -f "$csv" ] && tail -n +2 "$csv" | grep -cE '^[0-9]+,' || echo 0; }
last_it() { [ -f "$csv" ] && tail -n +2 "$csv" | grep -E '^[0-9]+,' | tail -1 | cut -d, -f1 || echo 0; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG/watchdog.log"; }

probe() {  # the kernel class that hangs on this host: GPU sort, three fresh processes
  for k in 1 2 3; do
    if ! timeout 15 .venv/bin/python "$M/scripts/f1_gpu_probe.py" > "$LOG/probe_$k.log" 2>&1; then
      log "probe $k FAIL: $(grep -E 'PASS|Error|Timeout' "$LOG/probe_$k.log" | tail -1 | cut -c1-80)"; return 1
    fi
  done
}

start=$(date +%s); attempt=0; crashes=0
while true; do
  attempt=$((attempt + 1)); it=$(last_it)
  if [ "$it" -ge "$ITER" ] && [ -s "logs/$TAG/last.pt" ]; then log "DONE it=$it rows=$(rows)"; break; fi
  if [ $(( $(date +%s) - start )) -gt $((MAX_HOURS * 3600)) ]; then log "GIVE UP after ${MAX_HOURS} h at it=$it"; break; fi
  log "attempt $attempt start (it=$it rows=$(rows) crashes=$crashes)"
  if ! probe; then log "GPU unhealthy, cooldown ${COOLDOWN}s"; sleep "$COOLDOWN"; continue; fi
  log "probe 3/3 pass, launching"
  RES=""; [ -s "logs/$TAG/last.pt" ] && RES="--resume logs/$TAG/last.pt"
  rows0=$(rows)
  setsid .venv/bin/python -u -m partymimic.train --robot f1 --log_dir "logs/$TAG" --seed 0 --iterations "$ITER" \
      --num_envs 4096 --motion_dir "$M/data/motions/f1" --ckpt_every 2000 --ckpt_minutes 3 --log_every 50 $RES \
      > "$LOG/attempt_$attempt.log" 2>&1 < /dev/null &
  PID=$!; last_change=$(date +%s); last_rows=$rows0; stalled=0
  while kill -0 "$PID" 2>/dev/null; do
    sleep 30
    r=$(rows)
    if [ "$r" != "$last_rows" ]; then last_rows=$r; last_change=$(date +%s); fi
    now=$(date +%s); lim=$STALL_RUN; [ "$r" -eq "$rows0" ] && lim=$STALL_PRE
    if [ $(( now - last_change )) -gt "$lim" ]; then
      stalled=1; log "STALL $(( now - last_change ))s without a new row (rows=$r it=$(last_it)) -> kill process group $PID"
      kill -TERM -- "-$PID" 2>/dev/null; sleep 10; kill -KILL -- "-$PID" 2>/dev/null; break
    fi
  done
  wait "$PID" 2>/dev/null; rc=$?
  it=$(last_it); log "attempt $attempt ended rc=$rc stalled=$stalled it=$it rows=$(rows)"
  if [ "$it" -ge "$ITER" ] && [ -s "logs/$TAG/last.pt" ]; then log "DONE it=$it"; break; fi
  if [ "$stalled" -eq 0 ] && [ "$rc" -ne 0 ] && [ "$rc" -ne 143 ] && [ "$rc" -ne 137 ]; then
    crashes=$((crashes + 1))
    log "self-exit rc=$rc; tail: $(grep -vE '^\s*$' "$LOG/attempt_$attempt.log" | tail -2 | tr '\n' ' ' | cut -c1-200)"
    if [ "$crashes" -ge 2 ]; then
      log "two self-exits: clearing the kernel caches (warp_h, inductor, triton) before the next attempt"
      rm -rf "$M/warp_h" "$M/inductor_h" "$HOME/.cache/torch/inductor" "$HOME/.triton" 2>/dev/null
      mkdir -p "$M/warp_h"
      export WARP_CACHE_PATH="$M/warp_h"
    fi
  fi
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ' | sed 's/^/gpu after attempt: /' | tee -a "$LOG/watchdog.log"
  sleep "$COOLDOWN"
done

if [ "$(last_it)" -ge "$ITER" ] && [ -s "logs/$TAG/last.pt" ]; then
  mkdir -p "$M/train/$TAG"
  cp logs/$TAG/train_log.csv logs/$TAG/args.json "$M/train/$TAG/" 2>/dev/null
  cp logs/$TAG/last.pt logs/$TAG/ckpt_*.pt "$M/train/$TAG/" 2>/dev/null
  log "exporting deploy ONNX"
  if PM_F1_DR_PROFILE=dr_v1 PM_F1_ANKLE_SCALE_MULT=0.5 .venv/bin/python tools/export_deploy_onnx.py \
       "logs/$TAG/last.pt" "$M/train/$TAG/${TAG}_deploy.onnx" > "$LOG/export.log" 2>&1; then
    log "EXPORT OK $M/train/$TAG/${TAG}_deploy.onnx"
  else
    log "EXPORT FAILED rc=$? (see $LOG/export.log)"
  fi
fi
log "watchdog exit"
