#!/bin/bash
# meta-agent detached job wrapper — do not edit
JOB_DIR='/root/ucloud-tmp/.meta-agent-jobs/job-a2c457a2fc7d4a85'
finish() { printf "%s %s\n" "$1" "$(date +%s)" > "$JOB_DIR/exit.tmp" && mv "$JOB_DIR/exit.tmp" "$JOB_DIR/exit"; }
cd '/root/ucloud-tmp/pm_v3b' || { finish 127; exit 127; }
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export PIP_PROGRESS_BAR="${PIP_PROGRESS_BAR:-off}"
bash -c 'set -o pipefail
bash run.sh full; rc=$?; date -u; echo exit=$rc; exit $rc'
code=$?
finish "$code"
exit "$code"

