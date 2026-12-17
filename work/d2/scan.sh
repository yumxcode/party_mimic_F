set -e
p=../../.venv311/bin/python
r=ref6; t=eval12000
for i in 1 2 3 4 5; do
 PYTHONPATH=tools $p refine.py $r/charleston.npz $t/trace.npz r$i
 r=r$i; t=t$i
 $p tools/check_motion_f1.py --npz $r/charleston.npz --json_out $r/gates.json > $r/log 2>&1 || test $? = 2
 REF=$r bash check.sh 12000 $t >$t.log 2>&1 || test -s $t/result.json
done
