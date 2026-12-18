#!/usr/bin/env bash
# Run on ucloud via remote_job_submit, with the archived D2 source and pinned motion directory.
set -euo pipefail
if [[ $# != 9 ]]; then
  echo "usage: $0 D2_DIR PYTHON MOTIONS NEW_RUN_DIR FIXUP_MANIFEST SEED ITERATIONS NUM_ENVS CKPT_EVERY" >&2; exit 2
fi
stack=$(realpath "$1"); python=$2; motions=$(realpath "$3"); output=$4
manifest=$(realpath "$5"); seed=$6; iterations=$7; envs=$8; ckpt_every=$9
[[ "$python" = /* && -x "$python" && -s "$manifest" ]]
[[ $(sha256sum "$stack/assets/f1/f1_party.xml" | cut -d' ' -f1) == 23f7b527febc1dace8c11472d7908546330b6ebd4774353a25e67ce8329df4b8 ]]
[[ $(sha256sum "$motions/charleston.npz" | cut -d' ' -f1) == 55e01e0b133c2931d2bd55b211b80d85145d826b6dda83ea6ec64d7868b94ca7 ]]
mkdir "$output"; output=$(realpath "$output")
cp "$manifest" "$output/data-manifest.json"
(cd "$motions"; sha256sum -- ./*.npz) > "$output/motion-sha256.txt"
if [[ ${F1_UNIFIED_SMOKE_ONLY:-0} != 1 ]]; then
  "$python" - "$output" "$seed" <<'PY'
import collections, json, pathlib, sys
p = pathlib.Path(sys.argv[1]); m = json.loads((p/'data-manifest.json').read_text())
expected = {r['staged_filename']: r['sha256'] for r in m['train']}
actual = {line.split()[1].removeprefix('./'): line.split()[0] for line in (p/'motion-sha256.txt').read_text().splitlines()}
frames = collections.Counter()
for row in m['train']:
    frames[row['category']] += row['frames']
assert m['umr_sha'] == '96221e13b3c792d0f717992dd221d4821ff56639'
assert actual == expected and len(expected) == len(m['train']), 'staged file inventory mismatch'
assert frames == m['frames_by_mode'] and set(frames) == {'walk', 'run', 'charleston'} and frames['charleston'] == 1016
PY
else
  [[ "$iterations" -le 20 ]]
  printf '%s\n' 'OLD LIBRARY ENVIRONMENT SMOKE ONLY' > "$output/SMOKE_ONLY"
fi
(cd "$stack"; sha256sum assets/f1/f1_party.xml; sha256sum pm/src/partymimic/*.py pm/src/partymimic/f1/*.py) > "$output/source-sha256.txt"
# Do not inherit unrelated experiments' PM_* overrides or hooks from the launcher.
while IFS='=' read -r key _; do [[ "$key" != PM_* ]] || unset "$key"; done < <(env)
unset PYOPENGL_PLATFORM
export PYTHONPATH="$stack/pm/src" OMP_NUM_THREADS=4 MUJOCO_GL=disable
[[ $(realpath "$stack/pm/assets/f1/f1_party.xml") = $(realpath "$stack/assets/f1/f1_party.xml") ]]
export PM_F1_DR_PROFILE=dr_v1_lite PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 PM_F1_ANKLE_DIAMOND_LIM=1
export PM_F1_W_ROOT_XY=0 PM_F1_ROOT_XY_STD=0.05 PM_F1_W_ROOT_VXY=0 PM_F1_W_FOOT_SLIP=0 PM_F1_FOOT_SLIP_V0=0
export PM_F1_W_TD_SLIP=0 PM_F1_TD_SLIP_V0=0.3 PM_F1_W_SWING_CLEAR=0 PM_F1_SWING_CLEAR_Z=0.08
export PM_HOOK="$stack/scripts/f1_fix2_hook.py" PM_HOOK_AT=100,2000,6000,11999
# Limit Inductor worker fan-out on this container; does not change training math.
export TORCHINDUCTOR_COMPILE_THREADS=${F1_COMPILE_THREADS:-1}
cmd=("$python" -u -m partymimic.train --robot f1 --seed "$seed" --iterations "$iterations" --num_envs "$envs"
     --motion_dir "$motions" --log_dir "$output/checkpoints" --ckpt_every "$ckpt_every" --log_every 50)
if [[ -n ${F1_HIST:-} ]]; then
  [[ $F1_HIST = 10 || $F1_HIST = 20 ]]
  cmd+=(--hist "$F1_HIST")
fi
if [[ -n ${F1_RESUME:-} ]]; then
  [[ -f $F1_RESUME && $F1_RESUME = /* ]]
  cmd+=(--resume "$F1_RESUME" --contact_reward "${F1_CONTACT_REWARD:-0.25}")
  sha256sum "$F1_RESUME" > "$output/resume-sha256.txt"
fi
(cd "$stack/pm"; env | sort | awk -F= '$1 ~ /^PM_/ || $1 == "PYTHONPATH" || $1 == "OMP_NUM_THREADS"'; printf '%q ' "${cmd[@]}"; printf '\n') > "$output/config.txt"
"$python" -m pip freeze > "$output/python-packages.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$output/gpu.txt"
cd "$stack/pm"
"${cmd[@]}" 2>&1 | tee "$output/collect.log"
