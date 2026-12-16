"""GPU health probe for the ucloud RTX 4090 host (2026-12-16).

The host hangs intermittently since its 2026-12-15 reboot: CUB / thrust sort-class kernels (torch.sort,
torch.randperm, torch.quantile, fancy indexing) and cuModuleLoadData stall for minutes at a time and then
work again; randn / rand / arange / cumsum / matmul never stalled. This probe runs the failing kernel class
with a faulthandler watchdog; the wrapper (scripts/f1_charleston_watchdog.sh) treats a non-zero exit or a
15 s timeout as "GPU unhealthy" and waits. Run with the training venv's python:

    timeout 15 pm/.venv/bin/python scripts/f1_gpu_probe.py
"""
import faulthandler
import sys
import time

import torch

faulthandler.dump_traceback_later(10)
torch.manual_seed(0)
t0 = time.time()
for i in range(300):
    x = torch.randn(18000 + i, device="cuda")
    v, _ = torch.sort(x)
    j = torch.randperm(18000 + i, device="cuda")
    r = v.sum().item() + int(j.sum().item())
    if i % 100 == 0:
        print("probe", i, round(time.time() - t0, 2), flush=True)
torch.cuda.synchronize()
print("PASS", flush=True)
sys.exit(0)
