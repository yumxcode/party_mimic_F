#!/bin/bash
# usage: gm_ckpt_export_launch.sh <acct-id> <project-id> <src-task-id> <tag> <ckpt-substr-csv> <clip_specs> <copy_dirs> <motion_dir> <task-suffix> <desc>
set -u
ID=$1; PROJ=$2; SRC=$3; TAG=$4; CKPTS=$5; SPECS=$6; COPY=$7; MDIR=$8; SUF=$9; DESC=${10}
cd ~/code/party_mimic_F
KEY=$(account-pool list | grep -E "id=${ID}[[:space:]]" | sed -E 's/.*api_key=([^ ]+).*/\1/' | tr -d ' ')
export HOME=/Users/yumx/code/party_mimic_F/.gmhome GM_API_KEY="$KEY"
gm task model list --task-id "$SRC" --page 1 --limit 100 > work/gm_models_$SRC.json 2>/dev/null
python3 - "$SRC" "$CKPTS" "$TAG" <<'PY' > work/${TAG}_ckpt_urls_b64.txt
import json, sys, base64
src, ckpts, tag = sys.argv[1:4]
d=json.load(open(f'work/gm_models_{src}.json')); rows=(d.get('data') or {}).get('rows') or []
want=[c.strip() for c in ckpts.split(',') if c.strip()]
urls={}
for r in rows:
    fn=str(r.get('fileName'))
    if any(w in fn for w in want) and fn.endswith('.pt') and r.get('policUrlDown'):
        urls[fn]=r['policUrlDown']
assert urls, f'no checkpoint urls for {want}'
print(base64.b64encode(json.dumps(urls).encode()).decode())
PY
B64=$(python3 -c "import json,base64,sys; d=json.loads(base64.b64decode(open('work/${TAG}_ckpt_urls_b64.txt').read())); u=list(d.values()); assert len(u)==1, list(d); print(base64.b64encode(u[0].encode()).decode())")
SCRIPT="gm-run party_mimic_F/scripts/f1_native_eval.py --ckpt_url_b64 $B64 --tag $TAG --clip_specs $SPECS --copy_dirs $COPY"
python3 - "$PROJ" "$TAG" "$SUF" "$DESC" "$SCRIPT" <<'PY' > work/gm_create_${TAG}_export.json
import json, sys
proj, tag, suf, desc, script = sys.argv[1:6]
print(json.dumps({
  "taskBaseInfo": {"projectId": proj, "taskType": "1", "trainType": "1", "taskName": f"pm-f1-{tag}-export{suf}",
                   "taskDescription": desc, "taskTag": ["partymimic", "f1", "walkrun"],
                   "goodsId": "ESKU000001", "imageId": "BJX00000396", "imageVersion": "V000452", "personalDataPath": ""},
  "taskCodeInfo": {"codeType": "2", "codeUrl": json.dumps([{"codeUrl": "https://github.com/yumxcode/party_mimic_F.git", "versionType": "1", "versionName": "main"}]),
                   "mainCodeUri": "party_mimic_F/scripts/f1_native_eval.py", "mainCodeName": "f1_native_eval.py", "mainCodeType": "1",
                   "mainWorkDir": "party_mimic_F/scripts", "hparamsPath": "", "startScript": script, "isOpen": "1", "pullSubmodules": "1"},
  "runtimeReminderConfig": {"enableRuntimeReminder": False, "reminderDurations": []}}, ensure_ascii=False))
PY
OUT=$(gm task create --file ./work/gm_create_${TAG}_export.json 2>&1)
echo "$OUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print('create:', 'ok' if d.get('success') else 'FAIL', (d.get('data') or {}).get('taskId'), d.get('error'))"
T=$(echo "$OUT" | python3 -c "import sys,json; print((json.load(sys.stdin).get('data') or {}).get('taskId',''))")
[ -z "$T" ] && exit 1
gm --yes task run --task-id "$T" 2>&1 | python3 -c "import sys,json; d=json.load(sys.stdin); print('run $T:', 'ok' if d.get('success') else 'FAIL', d.get('error'))"
echo "TASK ${TAG}_export $T" >> work/gm_tasks_walkrun.txt
