set -e
export PYTHONPATH=pm/src:pm/tools:tools MOTION_DIR=$PWD/ref6 PM_F1_DR_PROFILE=dr_v1_lite PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 OMP_NUM_THREADS=1
p=../../.venv311/bin/python
t=native/ckpt_$(printf '%06d' "$1").pt
if [ ! -s "$1.onnx" ]; then $p cpu.py pm/tools/export_deploy_onnx.py "$t" "$1.onnx"; fi
$p cpu.py tools/f1_charleston.py --motion "${REF:-ref6}/charleston.npz" --onnx "$1.onnx" --training "$t" --factory charles_actor:load --out "$2"
