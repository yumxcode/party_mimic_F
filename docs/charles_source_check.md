# 查尔斯源动作定位（2026-12-15，受阻）
本地 sim2real_fix2 @ 5af87ed，初查 git status -sb 干净。A22 基线和 A23 多种子限制见 sim2sim_report_fix2.md:4,17；修正入口 scripts/f1_ucloud_eval_fix2.sh、tools/f1_sim2real_metrics.py:79（v2.1）、tools/f1_acceptance.py。旧动作不作替代。
本地项目遍历文件名和压缩包成员名，检查 10053 份候选文本（小于 30 MB，排除版本库、宿主状态和依赖等），仅 Python 标准库两处无关命中。补查 6139 个非链接 NPZ 的成员名及小于 5 MB 的 name/label/source/meta/clip_id/path 字段，零命中、零读取错误。未根据无标签数值猜舞种。
sandbox_probe 的 granted roots 未列外部动作目录。robot_develop 指向的 /Users/yumx/code/UMR_weilai 和 /Users/yumx/code/Beyondminic-Weilai-X1 分别由 list_dir 返回 Permission denied: list_dir.path is outside workspace；两者内容未知。
ucloud remote_exec 从 /root/ucloud-tmp 遍历文件名、常见文本、NPZ 元数据、tar 成员名及小于 20 MB 的常见映射文本；不递归解析归档内的二进制轨迹。远端 charles_inventory_20261215_r1.json 已用 transfer verify 拉到本目录，正则、计数、命中、错误及含 dance 的 NPZ 去重文件名见该文件。零命中不排除别名或纯编号文件。
需要用户指定完整版路径或名称到 ID 的映射。未启动训练、仿真或打包。

## 联网补查（更新上节的未定位状态）
https://github.com/awsdkk/Unitree_g1_23dof_Training_Template/tree/10254bffe3e2527da7f7669fbb5a6c2a97b1eb43 → work/charles_audit/。tree.json 中 datasets/csv/kungfu_retargeted/Charleston_dance.csv 与 models/g1_23dof/Charleston_dance/Charleston_dance.csv 同 blob 3d703df49b447c64386636382d3d1f647639edf1（source.csv），后者旁有 100k ONNX 和 model_99999.pt，未核对原训练日志。
manifest.csv:129,134 键 dance1_subject2_150_700_cont_mask_inter0.5，610 帧、30 Hz、30 列，整文件采样时长 20.333 s、首末跨度 20.300 s。不是第 143 行 3945 帧的整场自由舞。对 source.csv[30:580,2] 与本地 data/umr_f1/lafan1_dance/dance1_subject2_smplx_weichai_f1_29.npz 的 qpos[:,2] 作 550 帧滑窗 Pearson 比较，最优偏移 150，r=0.8972，支持 LAFAN1 来源，不证明首尾 60 帧可删。
source.license 为 Apache-2.0，但上游 https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/README.md 指定 CC BY-NC-ND 4.0。https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en §2(a)(1) 允许非商业制作、复制改编，不授权公开分享改编。未核实独立商业或公开分发许可。需确认仅内部非商业使用或另有授权，未上传轨迹训练。

## 授权复核及运行前冻结：exp_2747a918（planned，未运行）
按 Charleston_dance.pkl、dance1_subject2_150_700_cont_mask_inter0.5 精确搜索及复核 Unitree 重定向数据，未核实能覆盖相同完整动作的更宽授权；教程引用和其他项目脚本许可不是数据授权。补查记录 .meta-agent/research/subtask-c788fea6/report.md。CC BY-NC-ND §1、§2(a)(1) 的 Share 以向公众提供为条件，受控云仅代处理、仅回传委托人不等同公开发布；但私有不免除 NC，未确认用途，也未确认第三方有独立授权。限制对象至少包括改编参考和可能内嵌动作的文件，不推断所有模型权重当然适用 ND。若目的商业化须另取许可。当前不生成改编件、不传输。
原 G1 CSV 的 30、580 两接缝关节最大单步差分别 0.03823、0.03998 rad；核心段最大 0.65370 rad/帧，需复核速度峰值，不推断 F1 可行。根四元数范数最大偏差 6.13e-7。
训练冻结：5af87ed A22 dr_v1，踝×0.5，seed 0，4096 环境，12k it，v6 库仅加目标；不混入 held-out。按 docs/acceptance_plan.md:13–16,26–30 四窗口，另加完整 Charleston（从首帧至 20.300 s 末采样，含两端过渡；无重置、无截断）。各自必须全过：A1 全程 z>0.25 m、倾角<0.8 rad，A2 训练段含目标≤50 mm、留出≤80 mm，A3≤0.20 rad，A4 双脚各≥90%且支撑有效，A5≤3%。
每次新 TAG 运行 bash scripts/f1_ucloud_eval_fix2.sh <TAG> <模型目录> full <部署ONNX路径>，核读 acceptance.json 每项，不能以退出码代替；另用相同最终图和随包轨迹跑 ucloud 独立 CPU MuJoCo 目标全段。记录逐脚支撑滑速和累计滑距、根水平误差和终点漂移、最低高度、最大倾角、失败时刻；滑移漂移不虚构仓库阈值。全程同输入比对训练及部署动作，逐元素 atol=1e-4、rtol=1e-4，非有限/缺帧/不一致一律不合格。失败保留全记录，另注册单变量迭代。

官方 GitHub API 原文及 blob 校验：work/charles_audit/upstream_readme.txt:8（89ed8addfae84a2a0b84744652f87f8f1543d2e7）指定数据许可；upstream_license.txt:15–16,26（f1820e8abf31a8e4b67ecce6553e6d790cd5b6ac）定义 NC、向公众提供和非商业改编边界。原始 API 响应同名 .json。合成验证命令及实际回放前置条件见 docs/charleston_eval.md，合成结果不计入实验。

## 私有研究运行记录（用户确认非商业，2026-12-15）
受控 ucloud:/root/ucloud-tmp/charles_r1，未公开分享。工作区 work/charles_audit/evidence/ 保存实际脚本、ref5/ 的轨迹与九门报告、各次配置及日志；复现用其中 tools/ref5.py（相对 tools/charles_prepare.py 仅 widen_deg 9→5，放到仓库 tools 下执行）。9° 左脚平贴失败；4° 内收失败；选通过九门的最小实测 5°，不是 A1–A5 结果。实际参考 1016 帧 50 Hz，左右支撑平贴 90.33/95.32%，双腿内收 2.46%。
exp_2747a918：初次 job-a71cad5298f84da2 运行约三小时无首次更新，停止。b2、c、d、e、f、g、h 各日志对应栈诊断、模块预载、单连接、同步启动、eager、禁用编译、全新缓存。ctrl.log 为不含目标的原库对照（job-2b643b9b12c74316），small.log 为512环境诊断，均未完成预热。无可用 checkpoint，未进入策略评测。
独立复现：在该远端目录执行 timeout -k 2 18 pm/.venv/bin/python -u trace.py。脚本仅用 torch，无动作或模拟器。work/charles_audit/trace/ 下 tracedefault.log 首次通过，但 default1/2 超时强杀，default3.log:9 CUDA misaligned address；异步错误不等于该行是根因。需修复或迁移受控 ucloud 后多次通过探针再用新 TAG 重训，不复用旧输出目录。仅限内部非商业使用。
