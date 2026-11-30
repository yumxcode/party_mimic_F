#!/bin/bash
# usage: gm_launch.sh <acct-id> <project-id> <tag> <motion_dir> <export_dirs_csv> <description> [seed]
# Creates + runs a PartyMimic F1 training task (12k it / 4096 envs, smoke-then-full) on gradmotion.
set -u
ID=$1; PROJ=$2; TAG=$3; MDIR=$4; EXPORT=$5; DESC=$6; SEED=${7:-0}; EXTRA=${8:-}
cd ~/code/party_mimic_F
KEY=$(account-pool list | grep -E "id=${ID}[[:space:]]" | sed -E 's/.*api_key=([^ ]+).*/\1/' | tr -d ' ')
[ -z "$KEY" ] && { echo "no key for id=$ID" >&2; exit 2; }
export HOME=/Users/yumx/code/party_mimic_F/.gmhome GM_API_KEY="$KEY"
SCRIPT="gm-run party_mimic_F/scripts/f1_train.py --smoke_then_full --iterations 12000 --num_envs 4096 --seed ${SEED} --tag ${TAG} --motion_dir ${MDIR} --export_dirs ${EXPORT} --pm_commit 8ee98945a36b4c4bd4288ba686989ec2029b3112 --extra \"${EXTRA}\""
python3 - "$PROJ" "$TAG" "$DESC" "$SCRIPT" <<'EOF' > work/gm_create_$TAG.json
import json, sys
proj, tag, desc, script = sys.argv[1:5]
print(json.dumps({
  "taskBaseInfo": {"projectId": proj, "taskType": "1", "trainType": "1", "taskName": f"pm-f1-{tag}",
                   "taskDescription": desc, "taskTag": ["partymimic", "f1", "walkrun"],
                   "goodsId": "ESKU000001", "imageId": "BJX00000396", "imageVersion": "V000452", "personalDataPath": ""},
  "taskCodeInfo": {"codeType": "2",
                   "codeUrl": json.dumps([{"codeUrl": "https://github.com/yumxcode/party_mimic_F.git", "versionType": "1", "versionName": "main"}]),
                   "mainCodeUri": "party_mimic_F/scripts/f1_train.py", "mainCodeName": "f1_train.py", "mainCodeType": "1",
                   "mainWorkDir": "party_mimic_F/scripts", "hparamsPath": "", "startScript": script, "isOpen": "1", "pullSubmodules": "1"},
  "runtimeReminderConfig": {"enableRuntimeReminder": False, "reminderDurations": []}
}, ensure_ascii=False))
EOF
echo "--- create"
OUT=$(gm task create --file ./work/gm_create_$TAG.json 2>&1)
echo "$OUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print('create:', 'ok' if d.get('success') else 'FAIL', (d.get('data') or {}).get('taskId'), d.get('error'))"
TASK=$(echo "$OUT" | python3 -c "import sys,json; print((json.load(sys.stdin).get('data') or {}).get('taskId',''))")
[ -z "$TASK" ] && exit 1
echo "$TASK" > work/gm_task_$TAG.txt
echo "--- run $TASK"
gm --yes task run --task-id "$TASK" 2>&1 | python3 -c "import sys,json; d=json.load(sys.stdin); print('run:', 'ok' if d.get('success') else 'FAIL', d.get('error'))"
echo "TASK $TAG $TASK" >> work/gm_tasks_walkrun.txt
