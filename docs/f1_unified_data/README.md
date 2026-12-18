# UMR 输入版本与运算记录

- 上游：`https://github.com/Lee-Weather/UMR`，2026-12-18 开工时从本地和 ucloud 分别查 `refs/heads/main`，均为 `96221e13b3c792d0f717992dd221d4821ff56639`。实际在 ucloud 用 detached HEAD 解出 `umr_data`；拉取作业 `job-6858223f51614c86` 成功。
- 对比基点是原命令集成登记的 `e4ea1c0767aea6e5724961ca751a4cf21334fe6f`（`37c6810` 记录）；`job-cbe47b930fe24cc9` 的 `git diff --no-renames --name-status` 是本目录的 `umr-diff.tsv`，`umr-tree.tsv` 含最新版本全部 821 个条目的 Git blob ID。两文件从 ucloud 做 SHA256 比对后取回。
- 变更全在 `F1_high`：新增 200 个 NPZ（`slowly_walk_v0` 98 / `run_plus_v0.2` 102）及 6 个说明/清单条目，更新 1 个总 README；没有修改旧轨迹。`F1` 210 条与旧点完全相同。`F1_high` 实际共有 350 个 NPZ，其中 `run_plus_v0.1` 47 与 v0.2 重合，不应重复作为独立样本；`walk_pure_v0.1` 103。包发布的 MP4 只按 Git tree 实际所见列举，不把 README 的外部视频链接当作已经下载的文件。
- `F1/` UMR 原始 `qpos` 的声明频率和 `robot_joint_names` 不可与 `F1_high` mjlab tracking 的 50 Hz、躯干→臂→腿顺序混用；后者由 `joint_names` 映射至 PartyMimic 腿→躯干→臂的 MJCF 顺序，根为世界坐标 base_link 米/wxyz。接触由当前 F1 模型足底 FK 推断，不把无标签的样本当作有力传感真值。
- 新目录无替代 Charleston。原训练 ref6 与历史部署 m16 的来源、完整性与不同验收结论见 `../f1_unified_baseline.md`。

当前版本清单只是**上游文件清单**；只有完成逐段审计和原始序列分组后生成的处理 manifest 才是可训练清单。

## 完整回审（未用于已报告模型）

ucloud `job-eaaee264c2df4b08` 成功，耗时 822 s。仅静态解析固定版本旧 NPZ 对象字符串关节名，不执行 pickle；旧格式读取错误由 207 降至 0。`full-audit-inventory.json` 保存 560 条源，`full-audit-manifest.json` 保存 193 走窗 / 39 跑窗 / 完整 ref6（135,678 / 10,398 / 1,016 帧）。其中 82 条来源不明确隔离，177 条来源保留，109 条不过门，33 条类别不适用，1 条重复。原训练仍使用 `prepared-manifest.json`；不能用回审的 233 个窗口替代其训练出处。
