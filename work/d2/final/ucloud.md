# 2026-12-16 UTC 运行核验
11:35:24 remote_exec ucloud: hostname 10-60-223-6 仍响应（容器名，不等于平台实例 ID），PID 1 tini；systemctl is-system-running: offline 仅指 systemd。此前 shutdown -h now 退出 1，Failed to talk to init daemon.
11:35:24–26 两端 command -v compshare 和 command -v ucloud 均无；connection_status: HTTP credentials (0): none，MCP 仅 web-search-prime，ucloud 仅 SSH。没有授权的管理接口，需控制台停机；无停机回执。
job_status job-0ff9811954b14cf1 (charles-d2) on ucloud: SUCCEEDED · exit 0 · 4915s · log 76028 bytes。PM_F1_ANKLE_DIAMOND_LIM=1 bash run.sh full。
远端 /root/ucloud-tmp/charles_d2/ 下 sha256sum，原始 checkpoint 经 transfer verify 回传：
```
23f7b527febc1dace8c11472d7908546330b6ebd4774353a25e67ce8329df4b8  pm/assets/f1/f1_party.xml
55e01e0b133c2931d2bd55b211b80d85145d826b6dda83ea6ec64d7868b94ca7  data/motions/f1/charleston.npz
1c0d7ce596ece5f57f17f988cfc05a1deb946f718bb9abc52b1c89d807109598  native/ckpt_012000.pt
c1fc8df272c383d47a7bbfab91f8b42608b87c400c45270a17fcaa1a44b3bc64  pm/logs/manual_20261216_095403_652/ckpt_012000.pt
4c2b390f558c17b7c2b28f5c352d79c294bcab4684d23718e47c00cea71305ae  manual_20261216_095403_652.log
```
本地 work/d2 下依次对应 final/f1_party.xml、ref6/charleston.npz、native/ckpt_012000.pt、full/ckpt_012000.pt、同名日志。native 仅保留 args、pi；results.json 的 training 是 native 摘要，motion 为训练后修正的 m16，不是 ref6。
