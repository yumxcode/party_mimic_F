set -e
p=../../.venv311/bin/python
$p mix.py "$@"
$p tools/check_motion_f1.py --npz $1/charleston.npz --json_out $1/gates.json > $1/log 2>&1 || test $? = 2
REF=$1 bash check.sh 12000 $1/e >$1/e.log 2>&1 || test -s $1/e/result.json
