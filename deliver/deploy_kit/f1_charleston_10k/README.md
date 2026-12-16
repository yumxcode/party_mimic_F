# F1 29DOF Charleston｜内部非商业仿真部署

仅限受控私有环境。不得公开分发改编轨迹、内嵌动作文件或本包。来源 Ubisoft La Forge LAFAN1（Harvey 等，2020），CC BY-NC-ND 4.0，见 upstream_license.txt；G1 版本 awsdkk/Unitree_g1_23dof_Training_Template @10254bffe3e2527da7f7669fbb5a6c2a97b1eb43，Charleston_dance；经 F1 重定向、支撑姿态处理和重采样。未做真机验证，本包不提供真机操作流程。

1. 在本目录执行 `shasum -a 256 -c SHA256SUMS`。将 ch_010000_deploy.onnx、同名 YAML 和 reference/charleston.npz 成套读取，不要用训练版 ref5 或旧舞蹈替换。
2. 使用仓库 F1 部署接口。YAML 中 policy_joint_names 为顺序，default_joint_pos 即 q0，joint_kp、joint_kd、action_scale 按名称取值；目标位置 q0 + action_scale × action，踝缩放已包含，不再减半。50 Hz，历史10帧，参考窗口 -1 至 +10，边界按仓库 DeployInputs 处理。根四元数 wxyz。1016 个采样点，首末跨度20.30秒，按每帧20ms播放占20.32秒。
3. 先用 CPU ONNX Runtime 的 CPUExecutionProvider，加载 ch_010000_deploy.check.npz 中与四个输入同名的数组，比较输出 action 与文件内 action（atol=rtol=1e-4）。这不是整段验收的替代。完整回放参见仓库 docs/charleston_eval.md，训练工厂为 `--factory charles_actor:load`，原生权重 ckpt_010000.pt，PYTHONPATH 包含 PartyMimic 的 src、tools 和本项目 tools。设置 PM_F1_DR_PROFILE=dr_v1、PM_F1_ANKLE_SCALE_MULT=0.5；仅在受控 ucloud 上仿真。
4. manifest 为仓库标准部署检查输出，逐帧统计以 reports/result.json 为准；四窗口详见 reports/acceptance.json。仅限本配置与此轨迹，不代表跨地面或真机性能。支撑期仍有滑移，详见验收报告。
