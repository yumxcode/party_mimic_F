"""Dry run of scripts/f1_ucloud_queue_fix2_d.sh with stub scripts: checks the control flow (rc parsed from the
training log, one retry after a failure, evaluation wait, final tables) without a GPU."""
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
tmp = Path(tempfile.mkdtemp(prefix="_qtest_d_", dir=root / "work"))
L = tmp / "L"
L.mkdir()
stub = tmp / "stub_train.sh"
stub.write_text("""#!/bin/bash
MODE=$1; ARM=$2; TAG=$3; L=$QD_L
if [ -f "$L/fail_first" ] && [ "$ARM" = sc1 ] && [ ! -f "$L/tried_$TAG" ]; then touch "$L/tried_$TAG"; echo "=== arm $ARM $TAG ==="; echo "=== train $TAG rc=1 ==="; exit 0; fi
mkdir -p "$L/train/$TAG" "$L/eval/${TAG}__acceptance"
echo x > "$L/train/$TAG/${TAG}_deploy.onnx"
for i in $(seq 1 45); do echo "{{}}" > "$L/eval/${TAG}__c$i.json"; done
echo "{{}}" > "$L/eval/${TAG}__acceptance/acceptance.json"
echo "=== arm $ARM $TAG ==="; echo "=== train $TAG rc=0 ==="
""")
py = tmp / "stub_py.sh"
py.write_text('#!/bin/bash\necho "$*" >> "$QD_L/py_calls.txt"\n')
for p in (stub, py):
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
env = dict(os.environ, QD_L=str(L), QD_PY=str(py), QD_T=str(stub))
(L / "fail_first").write_text("1")  # SC1 fails on its first attempt, TD2 never
r = subprocess.run(["bash", str(root / "scripts/f1_ucloud_queue_fix2_d.sh")], env=env, capture_output=True, text=True, timeout=300)
out = r.stdout
checks = {
    "exit 0": r.returncode == 0,
    "sc1 retried once": out.count("sc1 (attempt 1)") == 1 and out.count("sc1 (attempt 2)") == 1 and "sc1 rc=1 " in out and "sc1 rc=0 " in out,
    "td2 single attempt": out.count("td2 (attempt 1)") == 1 and "td2 (attempt 2)" not in out and "td2 rc=0 " in out,
    "both evals awaited": out.count(" eval done ") == 2,
    "QUEUE_D_DONE last": out.strip().splitlines()[-1].startswith("QUEUE_D_DONE "),
    "tables then decomposition": (L / "py_calls.txt").read_text().splitlines()[0].startswith("tools/f1_s2r_tables.py") and "f1_slip_decomp.py" in (L / "py_calls.txt").read_text().splitlines()[1],
    "no failures file": not (L / "queue_d_failures.txt").exists(),
}
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
print(out)
for p in tmp.rglob("*"):
    p.chmod(0o700) if p.is_dir() else p.chmod(0o600)
for d in sorted((p for p in tmp.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
    for f in d.iterdir():
        if f.is_file():
            f.unlink()
for d in sorted((p for p in tmp.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
    d.rmdir()
for f in tmp.iterdir():
    f.unlink()
tmp.rmdir()
sys.exit(0 if all(checks.values()) else 1)
