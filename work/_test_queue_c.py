"""Dry run of scripts/f1_ucloud_queue_fix2_c.sh with stub training / fine-tune / table scripts (catches unbound
variables and control-flow errors before the queue occupies the GPU). usage: python3 work/_test_queue_c.py"""
import os
import stat
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
tmp = root / "work" / "_qtest"
if tmp.exists():
    subprocess.run(["rm", "-rf", str(tmp)], check=True)
(tmp / "scripts").mkdir(parents=True)
(tmp / "fix2" / "eval").mkdir(parents=True)
(tmp / "fix2" / "train" / "f1_dance_drlite_k1_a50_s0_ucloud").mkdir(parents=True)
(tmp / "fix2" / "train" / "f1_dance_drlite_k1_a50_s0_ucloud" / "last.pt").write_text("stub")
for s in ("f1_dance_drlite_k1_a50_s1_ucloud", "f1_dance_drlite_k1_a50_s2_ucloud"):
    (tmp / "fix2" / "train" / s).mkdir(parents=True)
    (tmp / "fix2" / "train" / s / "last.pt").write_text("stub")

train_stub = r'''#!/bin/bash
# stub of the training script: arm <profile> <level> <tilt> [iters] [envs] [hook] [tag]
TAG="${8:-}"
[ -z "$TAG" ] && TAG="auto_$2_$3"
L=%s
mkdir -p "$L/train/$TAG"
echo "=== train $TAG: profile=$2 level=$3 iters=$5 envs=$6 seed=${SEED:-0} ==="
echo "=== train $TAG rc=0 $(date) ==="
touch "$L/train/$TAG/${TAG}_deploy.onnx"
mkdir -p "$L/eval/${TAG}__acceptance"
touch "$L/eval/${TAG}__acceptance/acceptance.json"
for i in $(seq 1 46); do touch "$L/eval/${TAG}__c$i.json"; done
echo "$TAG rc=0" >> "$L/train/status.txt"
echo "script exit status is 0 even if the training failed"
''' % (tmp / "fix2")
ft_stub = r'''#!/bin/bash
TAG="$1"
L=%s
mkdir -p "$L/train/$TAG"
echo "=== finetune $TAG: init=$2 it=${3:-3000} seed=${SEED:-0} w_xy=${WXY:-0} ==="
echo "=== finetune $TAG rc=0 $(date) ==="
touch "$L/train/$TAG/${TAG}_deploy.onnx"
mkdir -p "$L/eval/${TAG}__acceptance"
touch "$L/eval/${TAG}__acceptance/acceptance.json"
for i in $(seq 1 46); do touch "$L/eval/${TAG}__c$i.json"; done
''' % (tmp / "fix2")
py_stub = "#!/bin/bash\necho \"tables stub: $*\"\n"
td_stub = train_stub.replace('TAG="${8:-}"\n[ -z "$TAG" ] && TAG="auto_$2_$3"', 'TAG="${3:-auto_$2}"').replace("profile=$2 level=$3 iters=$5 envs=$6", "arm=$2 iters=12000")
for name, body in (("f1_ucloud_sim2real_train_fix2.sh", train_stub), ("f1_ucloud_fix2_finetune.sh", ft_stub),
                   ("f1_ucloud_fix2_td.sh", td_stub), ("stubpy", py_stub)):
    p = tmp / "scripts" / name
    p.write_text(body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)

src = (root / "scripts" / "f1_ucloud_queue_fix2_c.sh").read_text()
src = src.replace("cd /workspace/party_mimic_F", f"cd {tmp}")
src = src.replace("L=/root/ucloud-tmp/fix2; PY=/workspace/PartyMimic/.venv/bin/python", f"L={tmp}/fix2; PY={tmp}/scripts/stubpy")
assert str(tmp) in src and "/root/ucloud-tmp" not in src, "paths not rewritten"
src = src.replace("sleep 20", "sleep 1").replace("sleep 30", "sleep 1")
(test_script := tmp / "queue_test.sh").write_text(src)
r = subprocess.run(["bash", str(test_script)], capture_output=True, text=True, timeout=120)
print(r.stdout[-3000:])
print("STDERR:", r.stderr[-2000:])
ok = r.returncode == 0 and "QUEUE_C_DONE" in r.stdout and "unbound" not in r.stderr
names = ["s2", "s1", "sc1", "td2", "ft2s2", "cs2", "ds2", "f3s1", "f3s2", "ft2f3s1", "ft2f3s2", "L1", "L3", "r2b"]
missing = [n for n in names if f"{n} rc=0" not in r.stdout]
print("order:", [ln for ln in r.stdout.splitlines() if "rc=" in ln])
print("missing:", missing, "| status:", (tmp / "fix2" / "train" / "status.txt").read_text().count("\n"), "runs")
sys.exit(0 if ok and not missing else 1)
