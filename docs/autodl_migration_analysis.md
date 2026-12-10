# 远端训练切到 AutoDL：让 Meta-Agent 自动连接 / 上传 / 训练 / 下载 —— 方案分析

日期：2026-12-08 · 状态：分析（未实施）· 依据：AutoDL 官方文档调研报告 `.meta-agent/research/subtask-6767edf2/report.md`（44 个来源）、本机 meta-agent v0.17.3 能力契约、本仓库 `scripts/f1_train.py` / `scripts/f1_locogen_gm.py`

## 0. 结论

| 问题 | 结论 |
|---|---|
| 可行吗 | **可行，而且比 gradmotion 更直接**：AutoDL 给的是一台 root 权限的普通 SSH 机器，我这边的 `remote_exec` / `transfer` / `remote_job_submit` + `job_logs` / `resource_status` / `remote_session` 正好覆盖「连接、上传、后台跑、下载」四件事，不再经过 gradmotion 的 `gm task create` / `.pt` 伪装上传 / `model list` 那一套 |
| 哪一步不能自动 | **普通容器实例没有实例生命周期 API**（官方对比表：「是否支持API：容器实例=无」）。**开机**必须人在控制台点（或无卡模式开机）；连上之后的全部动作（传代码/数据、装环境、跑训练、监控、拉结果、`/usr/bin/shutdown` 关机）都能自动 |
| 要全自动开机 | 只能选 **容器实例 Pro**（有 `create / power_on / power_off / release / snapshot` API），代价：需实名/企业认证、系统盘 ¥0.1/日、无数据盘、IO 低于本地 NVMe。**建议先用普通实例半自动跑通，再决定是否升级** |
| 一次性准备 | ① 控制台配 SSH 公钥（本机公钥已读出，见 §3.1）② 在 meta-agent 登记 1 个 remote target（host/port/workdir/allowAuto）③ 首次开机装 uv + tmux（关机保留） |
| 本仓库代码改动 | **零改动即可跑**：`f1_train.py` 写死 `WS=/workspace`，在实例上做软链接 `/workspace → /root/autodl-tmp/workspace` 即可；产物目录 `/workspace/output` 的命名与 gradmotion 下载下来的完全一致，本地 `eval/<tag>/` 流程不变 |

## 1. AutoDL 平台事实（官方文档，已核对）

| 项 | 事实 | 对我们的影响 |
|---|---|---|
| SSH | `ssh -p <port> root@<host>`（如 `connect.nmb1.seetacloud.com` / `region-1.autodl.com`），默认密码；控制台「容器实例 → 设置密钥登录」粘贴公钥后，**重启后或新创建的实例都免密** | 公钥配一次长期有效；自动化只能走密钥，不能走密码 |
| 端口 / host key | 同地区实例 host 相同、端口不同；**重置系统 / 更换镜像会改 SSH 指纹**；克隆 / 迁移必然换端口；端口是否随普通重启变化文档未承诺 | 不把 `host:port` 写死；每次核对登录指令；重置后清 known_hosts |
| 存储 | 系统盘 30 GB 免费（不可扩容）；数据盘 `/root/autodl-tmp` 免费 50 GB（本地 NVMe，无冗余，关机/重置都保留，释放即清空）；文件存储 `/root/autodl-fs` 免费 20 GB（同地区共享，网络盘 IO 一般，inode 上限 20 万） | 代码、venv、缓存、产物全部放 `/root/autodl-tmp`；系统盘只留 miniconda |
| 释放规则 | **连续关机 15 天自动释放，数据不可恢复**；主机下架也会释放（提前 7 天标红） | 结果必须拉回本地（本来就是这么做的）；长期不用要保存镜像或至少每 15 天开一次机 |
| 计费 | 按量精确到秒，**开机计费、关机停止**；整点和关机各扣一次；无卡模式 ¥0.1/h（0.5 核 / 2 GB / 无 GPU，同时只能 1 台）；数据盘扩容按日计费「无论是否关机」 | 训练结束由我 `/usr/bin/shutdown`；控制台「定时关机」做兜底 |
| 关机 | 容器内 `/usr/bin/shutdown` 立即关机并停计费；**关机后标准输出不再可见** | 训练命令必须 `tee` 到文件 |
| 后台运行 | 平台无守护进程；SSH 断开会杀进程；`tmux` 默认未装（`apt-get install -y tmux`） | 用 `remote_job_submit`（持久作业，日志/退出码在实例的 job 目录）；`remote_session` 依赖 tmux，首次装一次 |
| 网络 | 地区共享带宽 3–10 Gbps，上下行相等，无独立公网 IP；跨地区公网传输约 10 MB/s；**学术资源加速** `source /etc/network_turbo` 只加速 github.com / githubusercontent / githubassets / huggingface.co，不承诺稳定，用完要 `unset http_proxy https_proxy` | 上游 PartyMimic 克隆、uv 下载 Python 需要 turbo；torch 走现有的阿里云镜像回退 |
| pip / conda | 镜像自带 Miniconda（`/root/miniconda3`），Python 3.10/3.12 可选；pip 默认国内源，阿里源高峰限速；`nvidia-smi` 显示的是驱动上限不是已装 CUDA | 我们用 uv 自建 venv，不用镜像的 torch；驱动版本要实测 |
| 开放端口 | 无公网 IP，不能开任意端口；每个实例的 **6006 / 6008** 映射了公网地址（控制台「自定义服务」复制）；内置 TensorBoard 读 `/root/tf-logs/` | 想看 TensorBoard：把 logdir 软链到 `/root/tf-logs`，或杀掉内置 TB 改 `--port 6007`；我这边用 `job_logs` + `train_log.csv` 监控即可 |
| 开放 API | 通用 API 只有 2 个：查余额、切 NFS；微信通知 `POST https://www.autodl.com/api/v1/wechat/message/send`（开发者 Token，≤50 条/日、≤5 条/分钟）；实例操作只有 **Pro API**（需实名/企业认证，`power_on` 只能 GPU 模式） | 普通实例：开机靠人；Pro：可编程开关机 |
| 价格 | 官网标价 RTX 4090 24 GB **¥1.88/卡时**（搜索结果，以控制台实时价为准；学生认证更低） | 一次 12k it / 4096 envs 训练在 gradmotion 4090D 上 0.58 h（舞蹈库）→ 约 ¥1–3/次；环境构建 ~15 min 另计 |

## 2. 需求 ↔ 工具映射（我这边）

| 需求 | 工具 | 说明 / 限制 |
|---|---|---|
| 自动连接 | remote target（operator 配置）+ `remote_exec` | 短命令 ≤ 10 min；`connection_status probe=true` 可探测；`resource_status target` 看 GPU |
| 上传代码 / 数据 | `transfer direction=push`（rsync/scp） | 本地路径必须在 workspace 内；远端路径必须在 target **workdir** 内（相对或绝对）；`verify=true` 对单文件比 SHA-256；目录不校验 → 远端 `sha256sum` 清单自行比对 |
| 后台训练 | `remote_job_submit`（持久作业） | 断连 / 重启不丢；日志和退出码在实例的 job 目录；`idempotencyKey` 防重复提交；`timeoutMs` 到 30 天；`outputs` 声明产物；**非 attended 调用只允许 `allowAuto=true` 的 target** |
| 监控 | `job_logs`（游标 / tail）、`wait_for {kind:job}`（单次 ≤ 30 min）、`remote_exec tail train_log.csv` | `f1_train.py` 用 `capture_output` 只在结束前打印尾 60 行 → 实时进度看 PartyMimic 的 `logs/<tag>/train_log.csv` |
| 下载结果 | `transfer direction=pull`（+ `verify`） | 拉到 `eval/<tag>/autodl/`，重命名 `.pt → .onnx` 后走现有验收脚本 |
| 交互式终端 | `remote_session`（tmux） | 实例默认无 tmux，首次 `apt-get install -y tmux` |
| 关机 | `remote_exec '/usr/bin/shutdown'` | 结果拉回并校验后再关 |
| 通知（可选） | AutoDL 微信 API（开发者 Token）/ meta-agent notify channel | 当前没有配置 notify channel；可选 |

**沙箱约束（已核实）**：本机 `~/.ssh/id_ed25519` 在沙箱 `readDenyPaths` 里，`ssh` 不在 `toolAccess` 白名单 → 我在 bash 里直接跑 `ssh/scp/rsync` **无法读到私钥**；必须走上面的内置远程工具（宿主层执行 ssh）。本机 OpenSSH 9.9、rsync 都在。

**remote target 的配置格式我没能确认**：能力契约只透露字段含义（`name`、host/port/user、`workdir`、`allowAuto`），安装目录读取被拒，试探 `remoteTargets` / `remote_targets` 两个键名 `system.info` 都不认（试探值已删除，项目层留下一个空的 `.meta-agent/config.json`，沙箱不允许我删，内容为 `{}`，无害）。→ 需要你按 meta-agent 文档登记，或允许我读安装目录以确定 schema。

## 3. 端到端流程

### 3.1 一次性准备（用户，约 10 分钟）

1. **配公钥**：AutoDL 控制台 → 容器实例 → 「设置密钥登录」→ 粘贴本机公钥（`~/.ssh/id_ed25519.pub`，已读出）：
   ```
   ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKfn2Rqq9VavS7OOENmZgendchLcMNuJvhk/9o0X6OlU 349588189@qq.com
   ```
2. **创建实例**：地区选就近（只影响 SSH 延迟，数据盘/文件存储按地区隔离）；GPU RTX 4090 24 GB ×1（与 gradmotion 的 4090D 24 GB 同显存，`num_envs 4096` 配置不变）；镜像选**最新的 PyTorch 2.x + CUDA 12.x + Python 3.12**（我们不用镜像里的 torch，但选 cu12.x 镜像可以把实例调度到驱动较新的主机）；数据盘默认 50 GB 够用（环境约 15 GB）。
3. **开机**：可以直接正常模式；想省钱先 **无卡模式**（¥0.1/h）传代码 + 装环境，再正常开机训练。
4. **兜底**：控制台设「定时关机」（如开机后 8 h），防止我会话中断后实例空转。
5. **把 SSH 登录指令给我**（`ssh -p <port> root@<host>`），或在 meta-agent 里登记 remote target：`name=autodl`、`user=root`、`workdir=/root`（这样 `/root/autodl-tmp`、`/root/autodl-fs` 都在允许范围内）、`allowAuto=true`、identity = 本机 ed25519。

### 3.2 首次环境准备（我做一次，关机后保留）

```
remote_exec autodl:
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; df -h / /root/autodl-tmp
  (command -v tmux || (apt-get update && apt-get install -y tmux))
  pip install -q uv && uv --version
  mkdir -p /root/autodl-tmp/workspace /root/autodl-tmp/uv-cache /root/autodl-tmp/uv-python
  ln -sfn /root/autodl-tmp/workspace /workspace          # f1_train.py 的 WS=/workspace 零改动
```
驱动实测决定是否需要现有的 CUDA-graph 规避（`f1_train.py` 对 driver < 12.4 已有回退，且规避补丁目前是**无条件**打的；若 AutoDL 驱动 ≥ 550，以后可以去掉补丁换速度，不在本次范围）。

### 3.3 每次训练（我做的 7 步）

```
# 1 代码打包上传（单文件，避免 scp 小文件慢；只带本次需要的目录，约 10 MB）
bash(local): git archive --format=tar.gz -o work/autodl/pmf_<sha>.tgz HEAD src assets/f1 scripts tools \
               data/motions/f1_all data/testsets/f1_dance_accept data/testsets/f1_walk_accept ...
transfer push  work/autodl/pmf_<sha>.tgz → autodl:/root/autodl-tmp/workspace/party_mimic_F.tgz  (verify=true)
remote_exec:   mkdir -p /workspace/party_mimic_F && tar xzf /workspace/party_mimic_F.tgz -C /workspace/party_mimic_F

# 2 提交训练（持久作业；turbo 只包住克隆/装环境阶段，用完 unset）
remote_job_submit autodl  idempotencyKey=f1_<tag>_s<seed>  timeoutMs=8h  outputs=[output/...]
  cd /workspace/party_mimic_F && export UV_CACHE_DIR=/root/autodl-tmp/uv-cache UV_PYTHON_INSTALL_DIR=/root/autodl-tmp/uv-python \
  && (source /etc/network_turbo; python -u scripts/f1_train.py --smoke_then_full --iterations 12000 --num_envs 4096 \
       --seed 0 --tag <tag> --motion_dir data/motions/f1_all --export_dirs <dirs> ; unset http_proxy https_proxy) \
  2>&1 | tee /workspace/train_<tag>.log

# 3 等待 / 监控
wait_for {kind:job, job_id}  (≤30 min/次)  ·  remote_exec 'tail -n 3 /workspace/PartyMimic/logs/<tag>/train_log.csv'  ·  resource_status autodl

# 4 下载结果（与 gradmotion 下载物同名：<tag>_ckpt_*.pt、<tag>_last.pt、<tag>_<clip>.onnx.pt、<tag>_train_log_csv.pt）
remote_exec 'cd /workspace/output && sha256sum *'   →  transfer pull /workspace/output → eval/<tag>/autodl/  →  本地 shasum -a 256 比对 →  *.onnx.pt 改名 *.onnx

# 5 关机
remote_exec '/usr/bin/shutdown'
```
LocoGen（`scripts/f1_locogen_gm.py`）同样复用 `f1_train.WS`，流程一致。

## 4. 本仓库适配点

| 适配点 | 现状 | 处理 |
|---|---|---|
| 路径假设 | `WS = /workspace`，repo 期望在 `/workspace/party_mimic_F` | 软链接 `/workspace → /root/autodl-tmp/workspace`，不改代码 |
| 上游 PartyMimic | 每次运行 `git clone --depth 1` github（已存在则跳过），`--pm_commit` 再 fetch 指定 sha | turbo 加速；turbo 失效时 `ghproxy.link` 克隆后把 origin 改回 github；clone 与 venv 都在数据盘，第二次起不再下载 |
| uv / Python 3.12 / torch | `uv sync --frozen`（torch 2.9.0+cu128 来自 download-r2.pytorch.org，失败回退阿里云镜像 + sha256 校验） | uv 会从 GitHub 下 python-build-standalone → 需要 turbo；缓存/Python 安装目录重定向到数据盘（否则吃 30 GB 系统盘）；PyPI 索引可选阿里云（lock 有 sha256，安全） |
| CUDA graph | 无条件打两处补丁（mjlab driver check、mujoco_warp `graph_conditional=False`） | 任何驱动 ≥ 525 可跑；先 `nvidia-smi` 记录驱动版本 |
| 数据量 | `data/motions/f1_all` 6.1 MB（152 段）、各 testsets ≤ 1 MB、代码 < 1 MB | 每次上传约 10 MB，秒级；不必走网盘 / 文件存储 |
| 结果量 | 每次训练 6 个周期 ckpt + last.pt + 16 个 ONNX + train_log（估计 200–300 MB） | 公网 5–20 MB/s → 1–3 分钟；可选训练中周期性 `transfer pull` 周期 ckpt |
| 实时日志 | `f1_train.py` 只在结束时打印尾 60 行 | 看 `train_log.csv` / TensorBoard（6006 自定义服务） |
| 磁盘 | 系统 30 GB / 数据 50 GB 免费 | venv ≈ 7 GB + uv cache ≈ 5 GB + 产物 < 1 GB → 数据盘够用 |

## 5. 风险与对策

| 风险 | 对策 |
|---|---|
| 会话中断 → 实例空转计费 | 控制台定时关机兜底；训练命令本身不关机，由我拉完结果后关 |
| 关机后 stdout 丢失 | 一切输出 `tee` 到 `/workspace/*.log`，结果落 `/workspace/output` |
| 15 天连续关机释放 / 数据盘无冗余 | 结果即时拉回本地 + sha256 校验；代码在 git；环境可 15 min 重建 |
| 重置 / 迁移后端口、host key 变化 | 每次开机核对登录指令并更新 remote target；清 known_hosts |
| turbo 不稳定 / 污染网络 | 只包住克隆与 uv 阶段，随后 `unset`；备选 ghproxy |
| 驱动过老 | 先 `nvidia-smi`；bootstrap 已有 driver < 12.4 回退；仍失败则换主机/镜像 |
| `remote_job_submit` 非 attended 被拒 | target 配置 `allowAuto=true` |
| `transfer` 目录不校验 | 远端 `sha256sum` 清单 + 本地比对 |
| root 公网 SSH 暴露 | 保留密钥登录；控制台密码设强密码；不在命令行里放任何 token（job 目录会记录命令） |

## 6. 路线对比

| | 普通容器实例（建议起步） | 容器实例 Pro |
|---|---|---|
| 实例 API | 无 | create / power_on / power_off / release / snapshot / image save |
| 认证 | 无 | 个人实名或企业认证 |
| 磁盘 | 系统盘 30 GB 免费 + 数据盘 50 GB 免费 | 系统盘 30 GB ¥0.1/日，无数据盘，IO 低于本地 NVMe |
| 开机模式 | 正常 / 无卡模式 | API 只能 GPU 模式 |
| 释放周期 | 连续关机 15 天 | 60 天 |
| 自动化边界 | 人开机，其余全自动 | 全自动（含 `start_command` 开机拉起） |

## 7. 待你确认 / 提供

1. 公钥是否就配上面那把（`349588189@qq.com`）。
2. 普通实例（半自动）还是 Pro（全自动）；地区选哪个。
3. remote target 的登记方式：贴 meta-agent 文档里的配置格式，或允许我读取 `~/.nvm/.../@meta-agent` 安装目录自行确定（上次被拒）。
4. 是否要微信通知（需要开发者 Token）。
