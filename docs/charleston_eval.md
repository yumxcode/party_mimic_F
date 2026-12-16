# Charleston 独立评估

仓库根目录合成单测：`.venv311/bin/python tools/test_f1_charleston.py -v`。仅 NumPy 合成记录、临时玩具网络（torch、onnx、onnxruntime）及 mock；不打开动作或启动物理。单测过不等于策略合格。

仅在用途与授权确认后，在 ucloud CPU 环境（另需 MuJoCo、仓库 F1 assets 可写临时 XML）运行，使用新目录：

```sh
python tools/f1_charleston.py --motion "$FULL_F1_NPZ" --onnx "$FINAL_DEPLOY_ONNX" --training "$TRAIN_TS" --out "eval/${TAG}_charleston"
```

`TRAIN_TS` 必须是同一 checkpoint 的可信 PyTorch TorchScript 推理封装（非裸 state_dict，非部署 ONNX 回读）。若使用原生训练推理，改用 `--training "$CHECKPOINT" --factory my_adapter:load`，在 PYTHONPATH 提供可信 `load(path: pathlib.Path)`，返回加载该 checkpoint 的 nn.Module。两者均要求 eval、CPU、无随机采样/额外内部历史，按 `proprio, root_quat_hist, ref_joint_pos, ref_root` 顺序接收四个一维 float32 tensor，含训练侧特征处理和归一化，输出未缩放 `(29,)` tensor。需训练方提供并验证封装与权重来源；脚本不能从未知 checkpoint 猜结构。部署图按 f1_deploy_inputs 的固定一维签名，输出 action。逐帧两侧各用一份相同输入副本，仅部署动作驱动物理和历史；逐元素 `abs(deploy-train) <= 1e-4 + 1e-4*abs(train)`。

要求随包 PartyMimic F1 50 Hz、标准关节序、body 0 为根，610@30 Hz 含两端重采样到 0..1015 共 1016 帧；不代做重采样或证明动作身份、过渡段真实性。固定踝倍率 0.5，1015 次控制间隔，末帧只推理不推进。跌倒或不一致仍继续；时间断裂、数值异常或推理异常判失败，保留可得前缀。result.json 查看 pass、单项、首个跌倒/不一致事件、输入哈希；聚合门槛无逐帧失败时刻。trace.npz 含逐帧状态、输入、动作及误差，异常末帧部分字段可能缺失，不可公开分发。

沿用训练段 A2、A3、A4、A5 门槛及 gate 7/9 公式；A1 严格 z>0.25、倾角<0.8。A4 每脚最低角点 <3 cm 连续 ≥8 帧，合计 ≥10 才有效，不回退至零散接触。滑移为相邻同支撑帧足底四角中心水平位移及速度；根水平误差和终点漂移均相对同帧参考，均仅诊断。独立结果不替代原四窗口 `bash scripts/f1_ucloud_eval_fix2.sh "$TAG" "$MODEL_DIR" full "$FINAL_DEPLOY_ONNX"` 与 acceptance.json 逐项复核。
