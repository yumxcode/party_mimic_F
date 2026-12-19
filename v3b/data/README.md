# v3b 共享参考，50 Hz

仓库根 `.venv311/bin/python -B v3b/data/build.py`；需本地 UMR 源、ref6 及原 v3 manifest。两次重建 manifest SHA256 均为 `1c7de3d822611ae92b5d228feee1320ca0e543db2800f4a17cfa46f0c34fbea5`。按 clips.file 与 split 消费，不能假定首条为训练。集成模板取 **train walk_ecf、run_aa6**，从 0 起周期 40、34 帧；勿照搬 v3 的硬编码前缀、周期、10 片断言。所有文件以 suite 的 S.load_reference 回读。舞为 ref6 1016 帧字节复制，不对舞应用走跑裕量（其参考踝仅约 .001 rad）。

manifest 继承 v3 源分组、原文件哈希、aliases、原始半开 interval 与 raw，生成后帧数看 frames。走跑从对应原文件各自独立拟合双髋差主频和相位、二阶谐波上身，原膝 P90 调制净空；共享下肢轨迹规则而非保留原步幅：侧摆、根高与速度规定，支撑时世界踝目标固定，摆动插值，二连杆 IK，FK 反复修正最低角高度和横向踝位，允许足底俯仰滚动。故验证是原受试者分离、同重定向器下的验证，不是自然原片泛化。走训练选 CMU111，避开与验证 CMU84 同为 20 号且拟合频相接近的 CMU74。

|片/源|稳定窗数、投影 m/s|W7 峰 mm 或 R7 Hz|W6/R6 p90 cm|普通/参考菱形最小 rad（约）|
|---|---|---|---|---|
|训练 ecf CMU111|165，.78|74.46|.661|.0986/.0419|
|验证 1df CMU84|165，.78|67.41|.661|.0986/.0450|
|训练 aa6 LAFAN4|95，1.58|2.941|.175|.0986/.0608|
|验证 da6 LAFAN5|95，1.58|2.922|.661|.0986/.0611|

所有窗误差 <.00002 m/s；四片双内收 0%，走双侧 loaded 平贴 100%，走 W7 频率 1.354，跑髋差 P90 ≥.889、膝 P90 ≥1.378。audit 按文件 stem，windows 从起帧 50 顺列；ordinary/velocity 为 manifest 轴序最小余量与最大相邻差分速率/URDF 上限；diamond、physical 依次左±右±，分别参考及物理界。gait 为真实 gait_metrics；self_geometry 是参考自比调用 C.geometry 的旧几何门（含被覆盖的旧跑门），无策略，root 中成功和误差为自比假设。跑实际使用 suite.runscore 的 run_geometry_proxy，R6 看 ref_drift_cm（25mm、踝原点），R7 看 cadence；仅为走通接口以几何掩码代替力，F1、负重等不作为真实动力学证据。原工具对恰 5 帧段的辅助 drift_rate 会产生 0/0 warning，保留 null，不影响门用中段漂移。以上仅参考 FK，不代表 5ms 安全、真实接触或训练通过。
