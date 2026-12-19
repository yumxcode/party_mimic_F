set -e
py=.venv311/bin/python
$py -B v3b/eval/check.py "$1"
$py -B v3b/control2/verify.py "$1"
$py -B v3b/eval/audit.py "$1"
d2=work/d2
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/$d2/pm/src:$PWD/$d2/pm/tools:$PWD/$d2/tools" MOTION_DIR="$PWD/v3b/data/train" PM_F1_DR_PROFILE=dr_v1_lite PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 $py -B work/d2/cpu.py v3b/eval/parity.py v3b/models/b8.pt "$1"
