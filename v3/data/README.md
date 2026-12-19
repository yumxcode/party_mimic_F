# V3 F1 小库（内部非商业，含受限 Charleston，不公开分发）

在项目根 `.venv311/bin/python -B v3/data/build.py` 重算（使用本地 work/UMR/umr_data、work/d2、docs/f1_unified_data、assets/f1、data/motions 和 tools，勿开 -O）。直接使用不需要重建。Charles PartyMimic F1 的 MotionLib.from_dir 传 `v3/data/train`，即 `tools/f1_unified_ppo.py` 的 `--motion-dir v3/data/train`，不要传父目录或混入 `val`。独立验证读 `v3/data/val`。每文件一个非循环片段，不跨文件差分；50 Hz、float32、body_pos_w[T,1,3] 世界米 Z 向上、body_quat_w[T,1,4] wxyz、joint_pos[T,29] rad 左腿右腿腰左臂右臂，joint_names 明列；前缀 walk_/run_/charleston_。按 manifest.json 的 clips[].file 和 sha256 传输，非按数组次序索引。脚本抽取本地 Charles `work/d2/pm/src/partymimic/f1/f1_constants.py` 实际 load_motion_npz 函数及关节表执行逐个回读，不需要 mjlab；本机没有 mjlab，未启动完整仿真/训练/渲染。

## 数据证据

* `f1_all_e6b.json`、`f1_all_roll.json` 是两份老库全量实测。158/168 段普通限位超过 1e-4 的均为零，但严菱形越界分别 122/116，单步差分超过 URDF 速度分别 65/61；不能整体沿用。旧 dance1/2 也不是 Charleston。
* `manifest.json.versions` 重算 prepared（71走32跑1舞）与 full-audit（193走39跑1舞）的窗口/来源，后者是回审非原模型数据。按归档 tree/diff、inventory 校验 e4ea1c0→96221e13：206 A、1 M，新增 NPZ 98 慢走（原回审仅23源接受）、102 跑包（仅29源接受，另51预留、18拒绝、3隔离、1异类）。跑包47与 v0.1 字节相同，不算新源。未联网：360 本地旧源全部复核 blob、SHA、帧数、频率、具名顺序和数值，47 新路径按 SHA 回指；153 新文件只有归档记录，没有冒充本地复验，全部不取。本版不是上游最新 HEAD 声明。
* `audit.json` 每来源含旧状态、本轮决定及备选窗拒因。仅挑 50Hz F1_high 中可归组、非预留、历史接受的 walk 和有明确跑源的 v0.1（旧 exclude 是包去重，不是质量背书，重新过门）；其余300不作候选。限定慢走 CMU 和正向有腾空跑；整源处理，滑窗走225步长75、跑150步长25，尾窗至少125，半开区间。按原 inventory.source_group（保守至受试者）每组取合格窗接触滑速 p90 最小者；预指派 CMU84 和 LAFAN subject5 验证，不因切窗重分，组与 aliases 均断言不交。仅供本轮内部验证，不是对既往模型的盲测。
* 训练 5 走 1103 帧（CMU 70/74/111/123/107）、2 跑 300 帧（run2 subject1/4）、完整舞 1016 帧；验证各一走一跑 225/150 帧。舞沿用 `docs/f1_unified_baseline.md` 指定完整训练目标 ref6（30Hz 610帧含过渡的50Hz版），逐字节复制，非自由舞；最新部署 m16 亦全测但系同源策略优化版，不混训、不称独立验证。训练按帧采样会偏舞，跑仅12.4%。走窗世界平面速度中位 0.361–0.482 m/s，含起停，不能代表常速全范围；跑 2.213/2.319，验证 1.815；训练跑连续腾空比 30%/13.3%，验证4%临界（原窗2%，对高度敏感）。

## 检验定义与边界

`clips[].raw/post` 对同区间修前/落盘回读后；speed 是平面差分 p10/50/90，forward 是旋入根局部的 x 速度中位，step、turn、acc 为最大三维步长 m、相对旋角 rad、加速度 m/s²。用 F1 MJCF FK 八个球底，contact 为左右最低点低于25 mm比例，strikes 为进入次数；flight 要求双足高于30 mm连续至少2帧；slip 用相邻帧同角点均低于10 mm的足，每足取可接触角点最小平面速再作 p50/90/99（m/s，滚动支点代理，非足心或测力真值，可能低估滑动）。无接触样本记99。完整门见 build.py:reject，跑滑速 p90 <0.60、其余 <0.32，全体 p99 <1.30。并不保证无滑移。

走跑关节做 σ1.8帧高斯平滑、普通交集限位内缩9 mrad、踝 pitch±0.68 roll 限至 [-.505,.545]，按最低点及快速摆脚小幅向上补根高；不改时间、xy或朝向。最大实改 0.122 rad、34 mm。跨全部输出实测普通余量 ≥8.99 mrad、严格菱形 [-.52,.56] 余量 ≥0.99 mrad（D2 [-.55,.59] 再加30 mrad），差分速度/URDF上限 ≤0.796，根步长≤56.5 mm、旋角≤0.087 rad、加速度≤27.5，最低点≥−1.90 mm。参考合格不代表物理子步、碰撞、执行器或闭环验收合格。
