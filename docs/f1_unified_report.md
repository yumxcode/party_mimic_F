# F1 通用走／跑／Charleston：ucloud 实验验收（未通过）

## 假设与方法

从 `0ed2bb5` 的 D2 奖励、观测、DR、四 tendon 物理出发，换入最新 UMR 分组处理数据，训练一套共享权重。完整 ref6 原样训练，m16 只作同源历史部署参考；两者均 1016 帧 / 50 Hz，不用其他舞蹈替代。门槛见 [冻结矩阵](f1_unified_acceptance.md)，[基线](f1_unified_baseline.md) 仅供回归。

UMR `96221e13b3c792d0f717992dd221d4821ff56639`，准确文件变更与处理记录见 [清单](f1_unified_data/README.md)。投影后在原门下入库 71 走窗（35,425 帧）、32 跑窗（8,946 帧）、完整 ref6。旧式 NPZ 中 207 条因 object 元数据不能安全解码而未入库，缺失明确标记；不能称全部原始条目已完成运动学核验。跑留出 roll 只作数据清单诊断，固定回归使用 e1b（每条实际 SHA 在 `sim.sha256.reference`）。

## 结果

| 候选 | CPU 固定参考（全部 26 条） | 主要失败 |
|---|---:|---|
| 10k | 2/26 | W6/W7、R9、完整 ref6 A4/硬菱形 |
| 12k | 2/26 | W6 9 条、R9 10 条、R8 8 条；ref6 A4 与菱形，m16 菱形 |
| 14k 继续训练，contact 0.25 | 1/26 | R9 10 条；ref6 与 m16 A4/菱形 |
| 14k 只将 contact 提至 0.75 | 2/26 | R9 仍 10 条，出现 1 条 R1，ref6 A4 及 21 子步越界；无可交付改善 |
| 14k 跑步参考腾空几何项 | 2/26 | R8 失败 9→6（相对同量对照）；R9 仍 10 条，R6 失败 7→8；ref6 A4 未过、15 越界子步，不构成修复 |

逐段门、帧数、摔倒时刻、四类或三类踝数据及输入身份见 [验收证据](f1_unified_evidence/)。12k ref6 全程回放且无倒地，A4 左／右 79.87% / 92.23%，左侧不足 90%；实测 16 个硬界越限子步（最小 −0.0190 rad），原始目标 285 帧越限，但参考硬界余量 +0.0310 rad。m16 A 门均过，仍有 5 个硬界越限子步。ref6 同输入 ONNX/Torch max abs 3.81e−6，1016 帧无不一致。训练栈原生独立从首帧播放 ref6、B3 和中速跑，到其 `T−1` 状态记录边界无终止；只能证实在训练栈能跑至末尾，不能用它覆盖 CPU 步态和菱形失败。跑训练代表参考腾空 5.65–28.95%，执行 0–0.73%；跑失败并非所有参考都无腾空。PD raw 目标投影对照：ref6 越界 16→3 子步但左脚平贴 79.87→78.62%，m16 A4 从通过变成 87.57% 左脚；B3 W6 仍失败。未采用该投影作为发布修复。

### 同一 ONNX 的集成诊断（不是最终验收）

命令是机身航向系 `vx` 前、`vy` 左、`yaw_rate` 左转为正；LocoGen 决定形态，经过 slew 的命令直接积分参考根 XY/yaw。跑和 Charleston 显式按参考播放，入口重锚定，保留全帧和惯性化；退出时使用最新排队命令并从当前参考根接续，走路振荡相位从暂停点恢复。该实现是 **有限会话预编排**，没有验证在线命令 lookahead 或端到端通信延迟。

三个 CPU 会话均完整、无摔倒、无重置：速度 2,551 帧，ref6/m16 各 3,078 帧。V1–V4 未过，V5 仅有限会话计算用时通过。1.0/1.4 m/s 误差 0.255/0.383 m/s，侧移 0.177 m/s；1.4 m/s 的参考支撑滑速 0.849 m/s，说明该高端口令生成参考也有缺陷。不能将训练数据覆盖或单独通过的口令外推成连续支持包络。六向均执行，`走→跑`、`舞→跑` 未稳定入带，`跑→走` 稳定 0.64 s 且峰值 0.580 rad；`走→舞/跑→舞/舞→走` 分别 0.18/0.44/0.16 s。ref6 会话 32 实测越限子步，且两版会话的参考跑段均出现硬界越限；各模式、各边界的原时序与接触/相位在 `cmd12_diag`。

## 产物及复现

ucloud 根目录 `/root/ucloud-tmp/f1_unified_96221/`。正式 12k 训练 `job-f39dea6f546e489c`（4859 s；最初 `job-be5bdadc7d084707` 退出 139，限制编译并行后成功），`unified_s0_c1/{config.txt,collect.log,checkpoints}`。104 个实发输入哈希与 stage 一致。LocoGen `job-697572a1d48b4483`，`locogen_s0/`。12k 固定 `job-dfea3b2d3f4b401c`，原生 `job-21453bf5448342fa`；14k 训练 `job-05e068ab5b5c4c5d`，固定 `job-63a7db6f2f5549b2` / `job-163d4b71448f45c0`；集成 `job-3600dcc84d3e4dd6`，视频 `job-2bf742b304b74ab8`。全量证据归档 `f1-full-evidence.tar.gz`，包括 checkpoint、日志、逐帧轨迹和三个 `command_videos/*.mp4`。版本化摘要与哈希见 `docs/f1_unified_evidence/`。

数据入口 `tools/f1_unified_data.py --project-ankles --include-private-charleston` 加 `tools/f1_unified_stage.py`；训练 `scripts/f1_unified_train.sh`；独立回放及导出见 [固定复现](../tools/f1_unified_reproduce.md)、`scripts/f1_unified_fixed_suite.py`；[命令复现](../tools/f1_unified_command_sim.md)。两套图均已产出，但只供仿真诊断。全程没有真机操作。

独立诊断包 `work/f1_unified/f1-diagnostic-standalone.tar.gz`（SHA256 `94f3ed7564b98c53f7284063db5988682a98554b2d33a350e963a2417850e977`），含共享 tracker、LocoGen、原始参考、时间线、依赖和全程视频，另有包内 `SHA256SUMS`；只供私有非商业仿真。全量远端证据归档 SHA256 `a082378a1be9e19f31b5927d35148fd00e5d34f6eb52492cab787b865c5c9714`。飞行臂日志、权重和全量轨迹另见远端 `flight14/` 与 `eval_flight14/`（`job-e8b47c83b41c4e27` / `job-e47acae7c30d47b1`）。

结论：现有共享候选不能发布为达标模型。加大原接触奖励和单纯提高参考腾空帧净空的两个方向都没有解除 R9；当前数据和训练 setup 下，有原始序列的闭环走、跑、舞适用门仍失败。下一步应先验证跑步触地/离地瞬间的垂向冲量与参考弹道可执行性，并对照相位条件与每模式采样覆盖，而不是重复提高接触奖励或放宽门。在线命令及最终使用同一通过权重的整链验收仍未完成。

模式等分 reset 对照（`job-fbd13f32bbc14931`）：同源再训练 2k，固定门 2/26，R9 仍 0/10，ref6 实测越限 17→9 子步但 A4 未过，m16 越限为零但 A4 未过。另以安全读出的完整 UMR 库单变量续训，详见 `exp_371d1c76`。

完整 233 窗口库的再训练也未通过（`job-3a021478387b44dd`）：14k checkpoint 已生成，独立固定套件 1/26，R9 0/10，ref6 A4 未过且 19 子步越限。由旧库续训时仅重置无法跨库映射的逐 bin 统计，保留权重、优化器、EMA 和衰减状态；首作业 `job-90653bf185de432a` 在初始化即因 953→3007 bin 不匹配退出。新库的 seen 代表窗会重选，1/26 不能直接当作完全配对估计。新增完整清单见 `f1_unified_data/full-audit-{manifest,inventory}.json`，该臂报告 `f1_unified_evidence/eval_full14_migrated.json`。

补充故障证据：在 12k 四条 seen 跑步中，参考双脚底大于 3 cm 的帧，机器人最低脚底高度中位只有 −0.15 至 −0.04 cm；其中双脚合计法向力 <10 N 的占比却有 25–46%。因此不能将几何腾空失败等同于所有参考腾空帧都有持续承载；抬脚净空、接触相位和真实力学腾空需要分开诊断。四段的垂向速度 p95 执行 0.25–0.41 m/s、参考 0.37–0.47 m/s。上述量不替代 R9。

原生交叉核对进一步用相同几何步态计算器评分（`f1_unified_evidence/native12-gait.json`）：B3 的 W6 p90 为 15.12 cm（>12），中速跑 R9 为 1.36%（<3.5）。这两个失败在训练原生栈也存在；不能归为 ONNX 导出或 CPU 栈独有的问题。原生仅这三条代表性探针，不是完整 26 条的交叉矩阵。

### H20 时序复验与当前阻塞

H20（`job-365076fe9fa240f6`）在相同 104 窗口、seed 0、D2 参数下从零完成 12000 步（4583 s）；固定评估 `job-18793ef32a654dbb` 全 26 条，2/26。W6 失败 9→8、W7 6→4，但历史上曾受益的 B10 此次仍不过 W6；R9 仍 0/10；ref6 A4 未过且 22 越界子步（H10 16），m16 虽通过 A1–A5 仍有 10 越限子步。参见 `f1_unified_evidence/eval_h20.json`。H20 日志与 checkpoint 在 `h20_s0/`，导出图在 `eval_h20/tracker.onnx`。

`phase-run4.json` 从同一 12k 跟踪轨迹和 D2 FK 检查 8 个参考离地窗口（≥4 帧），不是另一次训练。部分窗口机器人仍承载，另外一些已接近自由落体（拟合 COM 加速度约 −9.5 至 −9.9 m/s²）但脚底不足 3 cm；需拆开起跳时相与摆脚净空。B9 原参考 W6 p90 为 33.6 cm，且历史七种脚锁虽压低滑移但破坏关节速度/双支撑站距门。后续优先做同一菱形/关节约束下、无辅助根力的参考动力学可行性探针，再决定参考修复或接触相位控制。不放宽现门，不把再调标量奖励当作有证据的修复。

独立诊断包复现（解包后在 `f1_diagnostic_bundle/`）：`sha256sum -c SHA256SUMS`，使用 `requirements.txt` 中的依赖；固定回放 `MUJOCO_GL=disable python tools/f1_unified_run.py --onnx models/tracker.onnx --ref-npz reference/charleston-ref6.npz --out /path/new-trace.npz --json /path/new-result.json`；命令参考 `python tools/f1_unified_command.py --generator models/locogen.onnx --timeline reference/ref6-timeline.json --out /path/new-reference.npz --trace /path/new-compiler.json` 后用同一 runner 与 tracker 回放。无训练依赖的解包固定回放已在 ucloud 复验；验收失败仍保留。包内视频来自诊断会话，不是合格示范。

### 无根部辅助力的动力学排查（ucloud 复验）

`job-54522043153442c2` 用 D2 原 XML、接触单边摩擦棱锥和有界关节驱动力，在 1 cm / 3 cm 两种候选接触高度下计算逐帧浮基逆动力学残差；没有给根部施力，也没有把残差拟合当作闭环或验收门。标称重量 316.1 N，3 cm 口径下，`seen_run_4` 的 47 个无候选接触帧浮基残余力 p50/p90 为 97.6/199.8 N；原 Charleston 的 16 帧为 274.8/378.7 N；旧 B9 的双支撑残余力 p90 为 142.0 N。剔除离地段端点后，run4 七个持续 ≥4 帧离地段的内部残差中位仍为 78–159 N。残差受触地近似、数值差分和冲击影响，提示参考动态一致性存在问题，不构成在所有可行控制器上的不可行证明。

`job-3651a3c0a52e452b` 冻结同一 12k ONNX/初态，仅在 run4 已有离地窗口内部平移根，使 COM 走弹道，保持窗口首尾及关节原样。无接触残差 p50 由 97.6 降至 35.8 N，但 p90 升至 273.3 N，转接不可忽略；机器人腾空仍为 0.73%，R8/R9 仍失败。该诊断参考不替换任何正式测试或舞蹈资产，不纳入训练。工具 `tools/f1_unified_feasibility.py` 和 `tools/f1_unified_run_ballistic.py`；六组报告与对照见 `docs/f1_unified_evidence/feasibility/`，远端逐帧见 `feasibility/`、`ballistic/`。后续若修参考，应联立触地/离地时序、速度连续、接触力和几何约束，而不能只修离地段内部。当前尚无满足全部固定参考硬门并可进入最终在线链路验收的权重。
