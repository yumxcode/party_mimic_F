#!/usr/bin/env bash
set -eo pipefail
M=/root/ucloud-tmp/charles_d2
cd "$M/pm"
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4
export PM_F1_DR_PROFILE=dr_v1_lite PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1
export PM_F1_W_ROOT_XY=0 PM_F1_ROOT_XY_STD=0.05 PM_F1_W_ROOT_VXY=0
export PM_F1_W_FOOT_SLIP=0 PM_F1_FOOT_SLIP_V0=0 PM_F1_W_TD_SLIP=0
export PM_HOOK="$M/scripts/f1_fix2_hook.py" PM_HOOK_AT=100,2000,6000,11999
case ${1:-test} in
 test) n=20; ck=10; freq=1;;
 full) n=12000; ck=1000; freq=50;;
 *) exit 2;;
esac
tag=manual_$(date +%Y%m%d_%H%M%S)_$$
echo "Log: $M/$tag.log ; checkpoints: $PWD/logs/$tag"
.venv/bin/python -u -m partymimic.train --robot f1 --log_dir "logs/$tag" --seed 0 --iterations "$n" --num_envs 4096 --motion_dir "$M/data/motions/f1" --ckpt_every "$ck" --log_every "$freq" 2>&1 | tee "$M/$tag.log"
