# 独立行为对照：D2 12000，不合格

先见 `run_review.md` 与 `freeze.md`。本次只跑 CPU、无训练/渲染。精确结果 `D2/summary.json` → rows[].gates（最终口径）、metrics、sim、fraction；各行 `D2/<id>/result.json` 独立同内容。下层各段 `gates.json` 是第二轮判定器原始诊断（含旧跑高度、默认训练阈），不能当 v3 判定。

|固定/会话|通过|观察|
|---|---:|---|
|训练走+val走|0/6|所有稳定实速失败，窗均速 .021–.277 m/s，W6/7均失败，8f53 普通限位19采样越界|
|训练跑+val跑|0/3|髋节奏 2.42–2.57 步/s，R7 均可过，但 R9、R8、实速和普通限位全失败。沿参考净方向的窗均速 val/dad9/aa6 为 −.712/−.835/−.816 m/s，不能用模长掩盖反向|
|完整 ref6|0/1|A4 82.55/91.04%，普通7、菱形11次，单看未跌倒会漏判|
|额外 m16|1/1|91.36/91.15%，双限均零；同源补偿不是验证集|
|连续集成|0/1|14.58s 首倒（首跑内），普通804、菱形574次；完整70.72秒未重置，之后两次全舞是倒后输出，不代表独立舞能力|

11/12行未倒，6/12双限合法，最差组 .34746，宏均 .58429。未通过门不以均分补偿。固定走跑原参考本身也会有慢于下界或快于上界的窗口，不能据此取消实速门。走跑时钟只是低成本压力测试，不是物理可行性证明。会话 `D2/session.npz` 的 command 为前向标量（舞用0占位），phase 为源窗循环帧（舞原帧、桥−1），`schedule.json` 半开。训练走 e70a 和跑 aa6a 用髋同相事件截一周期，按命令/周期均速积分相位，回绕6帧交叠，朝向旋到+x，水平根按命令积分，斜坡不断相；跨技能30帧平滑桥，舞只平移对齐起点，未做接触锁定。根改写和桥都可能引入滑脚；不据此推断失败唯一来自策略。

## 复算与视频接口

仓库根运行（输出名必须不存在）：

```sh
.venv311/bin/python -B v3/eval/suite.py work/d2/12000.onnx rerun
.venv311/bin/python -B v3/eval/check.py rerun
```

复用根 tools/f1_unified_run 的独立 CPU MuJoCo 物理、传感器与 raw feed，运行时校验并替换三处源码片段，仅 raw actor 驱动、取消另一路推理、加子步状态。不依赖训练进程。工作树需保留 tools、work/d2、assets/f1 和 v3/data，禁用 -O。`trace.npz` 每行一份：50Hz time、frames、qpos、root_pos/root_quat(wxyz)/q、ref_root_pos/ref_root_quat/ref_q，joint_names、body_pos/ref_p、foot、force_l/r、actions、target_q、obs_history、tilt 等；200Hz sub_time、sub_state（MJCF qpos，首个为 .005s，初态用 qpos[0]）、sub_ankle_margin。终帧只推理不施加。视频用相同世界坐标和帧号，不重对齐或删倒地。内部受限素材不外发。raw PD 余量统计包含末次推理。旧几何检查器可能在仅5帧支撑的非门控漂移率给出 warning/null；未用它补门。

实测两次回放12份 trace SHA 一致（第二次修正各子段跌倒归属，整行硬门不变），check.py 验7347控制帧/29340子步、时钟和状态、逐帧重建四输入复推动作最大差0，D2 `.check.npz` 单样例误差9.54e−7。不是新pt原生全帧 parity。

## 新 pt 导出

仅同版 Charles PartyMimic F1 joint、H10 K10、D2 动作/观测与 PD 约定 checkpoint，不能把另一网络的 state_dict 改名。按 work/d2/check.sh，对可信 pt 从仓库根执行（替换路径）：

```sh
export PYTHONPATH="$PWD/work/d2/pm/src:$PWD/work/d2/pm/tools:$PWD/work/d2/tools"
export MOTION_DIR="$PWD/v3/data/train" PM_F1_DR_PROFILE=dr_v1_lite PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1 OMP_NUM_THREADS=1
.venv311/bin/python -B work/d2/cpu.py work/d2/pm/tools/export_deploy_onnx.py v3/new.pt v3/new.onnx
unset PYTHONPATH
.venv311/bin/python -B v3/eval/suite.py v3/new.onnx new
.venv311/bin/python -B v3/eval/check.py new
```

导出器优先使用 ckpt 内存在的 motion_dir，否则 MOTION_DIR；核实训练目录与导出 geometry/policy 误差，保留同名 yaml/check.npz。标准输入 float32 无 batch 展平 proprio[930]、root_quat_hist[80]（每历史帧实测/参考各4）、ref_joint_pos[348]、ref_root[84]（当前至+11，末端重复），action[29]。若训练代码不是 D2 同构，需在原训练端先适配并核验同输入原生 actor；本次没有新 pt，未测试新导出或声明全帧原生等价。
