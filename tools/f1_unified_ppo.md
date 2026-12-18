# D2 F1 H10 PPO refinement

Run from the repository root with the **same D2 training Python environment** used for `work/d2/run.sh` (on ucloud, e.g. `/root/ucloud-tmp/charles_d2/pm/.venv/bin/python`). Stage the new tool alongside the existing `tools/f1_unified_export.py`, `tools/f1_unified_stack.py`, and the repository's `work/d2` sources and assets; do not substitute an unrelated installed `partymimic`. Set `H10_CKPT` to a trusted D2 H10 `.pt` (the lightweight `args`/`pi` file is sufficient) and `MOTIONS` to the prepared **training-only**, mixed W/R/A D2 `.npz` directory. Keep fixed held-outs out of `MOTIONS`. See `work/d2/final/ucloud.md` for original checkpoint provenance. Never pass an untrusted pickle checkpoint.

```sh
PY=/root/ucloud-tmp/charles_d2/pm/.venv/bin/python
OUT=/root/ucloud-tmp/f1_ppo_trial
mkdir -p "$OUT"

# Fast real-physics smoke on ucloud: each iteration collects 32 transitions.
# A 3-step cap exercises timeouts; iteration 1 fits only the critic, iteration 2 updates the actor.
OMP_NUM_THREADS=4 "$PY" -u tools/f1_unified_ppo.py --device cuda:0 \
  --input-ckpt "$H10_CKPT" --motion-dir "$MOTIONS" --out "$OUT/smoke.pt" \
  --iterations 2 --num-envs 8 --rollout-steps 4 --max-episode-steps 3 \
  --epochs 1 --minibatch-size 16

# Scaling smoke: 2 x 4 x 4096 = 32768 real transitions (one 4096-world TrackingSim).
OMP_NUM_THREADS=4 "$PY" -u tools/f1_unified_ppo.py --device cuda:0 \
  --input-ckpt "$H10_CKPT" --motion-dir "$MOTIONS" --out "$OUT/scale-smoke.pt" \
  --iterations 2 --num-envs 4096 --rollout-steps 4 --max-episode-steps 3 --epochs 1

# First refinement run; preserve the original actor and use fresh output paths.
OMP_NUM_THREADS=4 "$PY" -u tools/f1_unified_ppo.py --device cuda:0 \
  --input-ckpt "$H10_CKPT" --motion-dir "$MOTIONS" --out "$OUT/refined.pt" \
  --iterations 100 --num-envs 4096 > "$OUT/train.log" 2>&1
```

Check `ppo_sim_steps`, nonzero `episodes`, finite losses/KL, and `actor_updated: true` in the second smoke iteration. For checkpoint/ABI testing without simulation, use `--device cpu --iterations 0` and export the copied checkpoint. The learner and unit tests run on CPU; a real CPU simulation smoke (`--device cpu --num-envs 2 --no-randomize`) also requires the installed mjlab/MuJoCo-Warp build to support CPU stepping. There is no fallback simulator. On ucloud start with eager collection to avoid outer graph capture and Warp conditional-node compatibility issues. Try `--compile-mdp` on CUDA only after the eager smoke succeeds; it compiles PyTorch tensor functions, not physics or resets. The float32 rollout storage uses roughly 0.75 GiB at `4096 x 24`, exclusive of simulation, library and learner allocations. If memory-limited, reduce `--rollout-steps` or `--minibatch-size` before reducing the world count.

```sh
"$PY" -m unittest discover -s tests -p test_f1_unified_ppo.py -v
"$PY" tools/f1_unified_export.py --ckpt "$OUT/refined.pt" --out "$OUT/refined.onnx"
```

The only output checkpoint is the deployable policy (`args`, `pi`, D2 policy-only metadata), atomically replaced every `--save-every` iterations and at completion. It is **not** a PPO optimizer resume or a D2 world-model resume. The frozen D2 policy normalizers and H10 ABI (`obs_history[1,10,99]`, `goal[1,730]` → `actions[1,29]`) are unchanged. A fresh value network uses D2 privileged critic features, and PPO samples an initial 0.15-standard-deviation diagonal Gaussian around the shared actor; the Gaussian parameters never enter export. The objective uses recorded `TrackingSim` rewards with the baseline D2 training kernels (no contact-imagination term or new foot rewards). GAE bootstraps D2 timeouts from the pre-reset successor, zeros the bootstrap on true failures, and stops eligibility traces at all resets. Sensing and action lag use the D2 path; `PM_F1_DR_PROFILE` defaults to `dr_v1_lite`, as in the original run. No root-force assist, skill dispatch, world model, or gradient through simulation is used.

Training reward is a diagnostic, not the success criterion. Replay the original and refined deterministic exports with the **same fixed W/R/A references**, perturbations and scoring in `docs/f1_unified_acceptance.md`; use `tools/f1_unified_reproduce.md` for the export/replay/parity commands. Do not retune gates or claim an improvement from PPO reward alone.

## Opt-in prototype: reference contact phase (H10 only)

`--reference-contact-phase` wraps a legacy H10 actor in a **single shared** policy: `a = parent(history, goal) + residual(phase(goal))`. The parent, including its normalizers and reference skip, is frozen. The residual is a 30 → 32 (`tanh`) → 29 MLP with a zero final weight and bias, so initial Torch action predictions exactly match the parent on valid finite inputs. There is no skill dispatch or runtime switch. PPO uses the same call in rollout and minibatch recomputation, and otherwise keeps the critic, exploration, reward, and clock unchanged. This flag does not enable `--geometry-objective`; leave that off for an isolated comparison.

**Feature contract (`sole_window_v1`).** Decode the ten existing 73-value goal rows (`f+1…f+10`, at 50 Hz), using vertical root displacement (index 2), row-major first two rotation columns (3:9), and the first 12 raw joint angles (15:27), all zero-based. Recover the third rotation column by a cross product. Use reduced FK with the pinned MJCF leg chains and four sole spheres per foot to find the lowest sphere surface for each foot, relative to the current reference root. Subtract the horizon-wide minimum over steps and both feet. For each step and foot, estimate vertical speed magnitude by forward difference with a backward difference at the last sample. Use `support = sigmoid((0.025 − clearance_m)/0.010) * sigmoid((0.25 − speed_mps)/0.10)` and `flight = (1 − left_support) * (1 − right_support)`. Flatten `[left_support, right_support, flight]` in time order. The same continuous tensor calculation is traced into ONNX. No contact labels, live state, clip IDs, or side-channel input are used.

This is a **proxy**, not contact ground truth or a cyclic phase clock. The goal has no absolute root/ground height. A whole elevated window can look like support; different minima in overlapping windows can change the proxy, and repeated clamped rows have zero internal finite-difference speed. Thresholds are fixed prototype constants, not fitted. Do not interpret the scores as new acceptance metrics.

Checkpoint format is still `args`/`pi`; the opt-in checkpoint adds `args.reference_contact_phase = "sole_window_v1"` and has `parent.*` and `residual.*` weights. Use the updated `tools/f1_unified_export.py` to load it strictly, not a legacy D2 actor constructor. Tagged checkpoints retain their architecture even if the flag is omitted on a subsequent invocation; supplying the flag again does not double-wrap. Untagged checkpoints with the flag off still use the original policy and checkpoint schema. Both exports keep the same external ABI and use the same unmodified runner and scoring.

Local validation without training or simulator steps (use the D2 Python environment plus `onnx` and `onnxruntime`):

```sh
"$PY" -m unittest discover -s tests -p test_f1_unified_phase.py -v
"$PY" tools/f1_unified_ppo.py --device cpu --iterations 0 --reference-contact-phase \
  --input-ckpt "$H10_CKPT" --motion-dir "$MOTIONS" --out "$OUT/phase_init.pt"
"$PY" tools/f1_unified_export.py --ckpt "$OUT/phase_init.pt" --out "$OUT/phase_init.onnx"
```

Before any follow-up training, compare parent vs zero-init Torch outputs and verify Torch/ONNX parity on representative rollout histories and goals (including clip tails). Evaluate any subsequently trained candidate against the same parent, held-outs, seeds, and frozen W/R/A gates; the prototype makes no improvement claim.
