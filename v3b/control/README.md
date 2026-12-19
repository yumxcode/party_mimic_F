# b8 共享 PD 补偿，冻结七行

仅在原 replay 的 raw.copy() 处生成 applied_target_q。每帧仍用 b8.onnx 和实际状态闭环，历史保留原 action。输入为当前关节位置/速度、当前 qpos 正运动学足姿与足高，以及外部参考相邻两帧的水平速度模（末帧不施加）。近地足姿回正、中速髋外展、快速髋差速补偿连续调权；q+25ms×qd 预测的普通限位和踝菱形超出内缩区时反推 PD 偏置。不读取接触、标签或绝对时刻。不是硬安全证明。trial 仅筛选，平贴为近似，不代替正式评分。val 参与选型。

从仓库根目录逐条执行，crepeat 换成未占用 c 开头字母数字名。参数依次为回正、菱形制动、髋差速、中速外展、中速附加回正。c1 用 1.4 4 .08 .03 0（当时后两项为常量），c2 用 1.4 4 .04 .015 .75。c1 双限全过但走 W4 失败，c2 会话菱形越限一次，按冻结排序选 c3。

```bash
py=.venv311/bin/python
$py -B v3b/control/run.py trial 1.4 5 .08 .015 .75 3 2
$py -B v3b/control/run.py crepeat 1.4 5 .08 .015 .75
$py -B v3b/eval/check.py crepeat
$py -B v3b/control/verify.py crepeat
$py -B v3b/eval/audit.py crepeat
d2=work/d2
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/$d2/pm/src:$PWD/$d2/pm/tools:$PWD/$d2/tools" MOTION_DIR="$PWD/v3b/data/train" PM_F1_DR_PROFILE=dr_v1_lite PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 $py -B work/d2/cpu.py v3b/eval/parity.py v3b/models/b8.pt crepeat
```

c3：suite、session、schedule SHA 与 freeze.md 一致。6389 帧、25528 子步，check 原动作重推峰差 0，fixture 9.54e-7，verify 施加目标逐元素一致，parity.json 同输入原生与部署动作峰差 4.77e-6，零不符。7/7 无倒、普通/菱形实测最小余量 0.009815/0.023474 rad，四段舞 A4 双侧最低 92.39%。5/7 整行通过，非全过：val 跑 R9 髋差 p90 0.757 < 0.82；会话两跑命令误差 0.20845/0.20639 > 0.20，07 桥未按时稳定，快稳 4/6。以 c3/summary.json 为准。未训练、未渲染。
