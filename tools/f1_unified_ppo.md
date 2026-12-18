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
