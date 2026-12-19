#!/usr/bin/env bash
# Trusted local F1 D2 checkpoints only. Usage: bash v3b/eval/export.sh id [id ...]
set -eu
cd "$(dirname "$0")/../.."
if (($# == 0)); then echo "usage: $0 id [id ...]" >&2; exit 2; fi
unset PYTHONOPTIMIZE PYTHONPATH
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=.venv311/bin/python
d2=work/d2
native() {
    PYTHONPATH="$PWD/$d2/pm/src:$PWD/$d2/pm/tools:$PWD/$d2/tools" \
    MOTION_DIR="$PWD/v3b/data/train" PM_F1_DR_PROFILE=dr_v1_lite \
    PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 \
    "$py" -B "$d2/cpu.py" "$@"
}

# Preflight the entire batch; never overwrite previous evidence.
for id in "$@"; do
    [[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ && -s v3b/models/$id.pt ]] || {
        echo "Invalid id or missing v3b/models/$id.pt" >&2; exit 2; }
    for path in "v3b/eval/$id" "v3b/models/$id".{onnx,yaml,check.npz}; do
        if [[ -e $path || -L $path ]]; then echo "Already exists: $path" >&2; exit 2; fi
    done
done
for id in "$@"; do
    m=v3b/models/$id
    echo "=== $id ==="
    [[ ! -e $m.onnx ]] || exit 2
    native "$d2/pm/tools/export_deploy_onnx.py" "$m.pt" "$m.onnx"
    "$py" -B v3b/eval/suite.py "$m.onnx" "$id"
    "$py" -B v3b/eval/check.py "$id"
    "$py" -B v3b/eval/audit.py "$id"
    native v3b/eval/parity.py "$m.pt" "$id"
done
