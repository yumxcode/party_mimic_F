# Unified D2 tracker: fixed-reference CPU reproducer

Run from the repository root. Replay needs NumPy, MuJoCo and ONNX Runtime; export and checkpoint parity additionally need `torch`, `onnx` and the dependencies of the **work/d2** PartyMimic training Python environment (including `mjlab`, imported transitively). No training simulator, CUDA device, reference generator or integrated chain is used. Only load a trusted `.pt` checkpoint: Torch checkpoint loading can execute pickle code.

```sh
python tools/f1_unified_export.py --ckpt /path/to/ckpt.pt --out /scratch/d2.onnx
python tools/f1_unified_run.py --onnx /scratch/d2.onnx --ckpt /path/to/ckpt.pt \
  --ref-npz work/d2/final/charleston.npz --out /scratch/charleston.npz \
  --json /scratch/charleston.json
python tools/f1_unified_parity.py --onnx /scratch/d2.onnx --ckpt /path/to/ckpt.pt \
  --trace /scratch/charleston.npz --json /scratch/parity.json
```

Use the same ONNX with any other PartyMimic motion NPZ (`fps`, `joint_pos`, `body_pos_w`, `body_quat_w` in wxyz; pelvis first; D2 order if `joint_names` is supplied and assumed otherwise). All native 50 Hz samples, including the last, are used. Other rates are interpolated on a uniform 50 Hz grid through the last tick at or before the source endpoint. Goals are based only on the supplied reference, using MotionLib's heading frame, finite differences and clamped future indices. A clamped index retains the last reference velocity; it does not imply zero velocity. In particular, the new preprocessing uses `R.T @ world_velocity`, not the doubly transposed velocity in legacy NumPy `RefStream.preprocess`.

The unchanged H10 ABI (`f1_d2_external_goal_v1`) uses float32 `obs_history[1,10,99]`, `goal[1,730]` → `actions[1,29]`. H20 (`f1_d2_external_goal_h20_v1`) uses `obs_history[1,20,99]` and the same goal/action interface; K is still 10. Both keep checkpoint normalization inside the actor. Export takes H from checkpoint `args.hist`; replay, parity, and command sim take H from the static ONNX shape and require matching metadata. A parity checkpoint and the trace must both match that history. Histories are ordered oldest to newest and initialized by repeating the first observation. Mounting tilt and gyro bias are zero by default (nominal sensing); use `--tilt-deg ROLL PITCH` and `--gyro-bias X Y Z` (rad/s) to exercise the stateless D2 observation transform. Tilt changes the gyro, gravity and relative orientation blocks, not the number of inputs. The rollout uses D2's hard-tendon MJCF, PD settings, 0.5 ankle action-scale multiplier and 4 substeps per control tick. It starts once from reference frame zero and its finite-difference velocity. It never resets on a fall. With `--ckpt`, the eager actor sees the exact same raw tensors as ORT on each frame, including the terminal frame; match criterion is `abs(a_onnx - a_torch) <= 1e-4 + 1e-4 * abs(a_torch)` at every joint.

Optional `--legacy-onnx work/d2/final/12000.onnx` compares the old raw-input ABI on the same simulated states and reference. This is a diagnostic, not Torch parity or a gate: weights may differ and the final lookahead window differs even for identical weights (`DeployBlink` differences a clamped window; MotionLib computes endpoint velocities before clamping indices). `legacy_audit.interior` excludes those final 11 frames. The optional diagnostic is H10 and nominal-sensing only.

## H20 trial against the 12k H10 baseline

Use the exact original 104-clip D2 training snapshot, not a rebuilt/expanded library and not the post-training m16 Charleston in place of the original training clip. The old run recorded `/root/ucloud-tmp/charles_d2/data/motions/f1`; see `work/d2/final/ucloud.md` for provenance. The full snapshot is an external prerequisite. Record the sorted per-file hashes and check them against the original snapshot; a count of 104 alone does not verify identity.

Train from scratch in the original D2 training environment, holding the 12k schedule, seed, data, and other recipe settings fixed. The following reproduces the `work/d2/run.sh full` invocation with `--hist 20` added, portable paths, and a separate log directory. Set `D2_TRAIN_PYTHON`, `D2_OLD104`, and `OUT` to absolute paths; use a fresh `OUT`.

```sh
set -eu
mkdir "$OUT"
(
  cd "$D2_OLD104"
  set -- ./*.npz
  test "$#" -eq 104
  LC_ALL=C; export LC_ALL
  shasum -a 256 ./*.npz
) > "$OUT/train104.sha256"
(
  export PM_HOOK="$PWD/work/d2/scripts/f1_fix2_hook.py" PM_HOOK_AT=100,2000,6000,11999
  cd work/d2/pm
  export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4
  export PM_F1_DR_PROFILE=dr_v1_lite PM_F1_ANKLE_DIAMOND_LIM=1 PM_F1_ANKLE_SCALE_MULT=0.5 PM_F1_TILT_IN_OBS=1
  export PM_F1_W_ROOT_XY=0 PM_F1_ROOT_XY_STD=0.05 PM_F1_W_ROOT_VXY=0
  export PM_F1_W_FOOT_SLIP=0 PM_F1_FOOT_SLIP_V0=0 PM_F1_W_TD_SLIP=0
  "$D2_TRAIN_PYTHON" -u -m partymimic.train --robot f1 --motion_dir "$D2_OLD104" \
    --log_dir "$OUT/train_h20" --seed 0 --iterations 12000 --num_envs 4096 \
    --hist 20 --goal_frames 10 --ckpt_every 1000 --log_every 50
) > "$OUT/train_h20.log" 2>&1
```

From the repository root, set `H10_CKPT` to the trusted original D2 12k checkpoint (not the old raw-input ONNX). Export and run both models on the **same** fixed reference and nominal settings. Repeat with the same fixed-reference suite and scoring settings for any comparison beyond this one clip.

```sh
H20_CKPT="$OUT/train_h20/ckpt_012000.pt"
ref=work/d2/final/charleston.npz
for h in h10 h20; do
  ckpt="$H10_CKPT"
  if [ "$h" = h20 ]; then ckpt="$H20_CKPT"; fi
  "$D2_TRAIN_PYTHON" tools/f1_unified_export.py --ckpt "$ckpt" --out "$OUT/$h.onnx"
  "$D2_TRAIN_PYTHON" tools/f1_unified_run.py --onnx "$OUT/$h.onnx" --ckpt "$ckpt" \
    --ref-npz "$ref" --out "$OUT/$h.npz" --json "$OUT/$h.replay.json"
  "$D2_TRAIN_PYTHON" tools/f1_unified_parity.py --onnx "$OUT/$h.onnx" --ckpt "$ckpt" \
    --trace "$OUT/$h.npz" --json "$OUT/$h.parity.json"
done
```

To run the staged command scorer, set `LOCOGEN_ONNX` to the same CPU generator (with adjacent JSON) for both trackers:

```sh
for h in h10 h20; do
  "$D2_TRAIN_PYTHON" tools/f1_unified_command_sim.py --generator "$LOCOGEN_ONNX" \
    --onnx "$OUT/$h.onnx" --out "$OUT/command_$h"
done
```

Run the scorer invocations independently if `set -e` is active and one fails its gates. These are training and simulation commands only; no H20 performance or deployment claim is made here.

## Files and failure reporting

- `--out`: legacy sim2sim fields (`q`, `body_pos`, `body_R`, `root_pos`, `root_quat`, `ref_p` [tracked-body XYZ], `ref_q`, `ref_root_pos`, `ref_root_quat`, `actions`, `frames`, joint/body names), plus `time`, `frames_total`, raw `obs_history` and `goal` (batch axis omitted), full `qpos/qvel`, tilt, foot pose and normal loads (`force_l`, `force_r`). `train_actions` and `legacy_actions` appear only when requested. Actions are frame-aligned: the last one is inferred but not applied.
- `<stem>_motion.npz`: the legacy 50 Hz PartyMimic format for `check_motion_f1.py --npz ... --fps 50` or `f1_gait_metrics.py`. The main trace can also be consumed by the legacy rollout renderers.
- `ankle_margin[N,4]` is `min(value - lower, upper - value)` for each named tendon. `sub_ankle_margin[(N-1)*4,4]` and `sub_ankle_value` record every **post-step** sample; `sub_frame` denotes the destination control frame, `sub_step` is 1–4. A negative margin is an excursion, not an implicit projection or clamp. Frame 0 is sampled separately.
- `--json`: legacy pose-error summaries, input hashes, `frames_played`, `frames_total`, `complete`, `success`, `fell_at`, `fell_at_s`, `ankle`, and `parity` (`null` if omitted). A complete fall still writes all frames and exits 0, but has `success=false`. A runtime error exits 1 with `error` and its stage/frame (and a valid prefix when available); parity mismatch also exits 1. Use fresh output paths and check `complete` before scoring. Ankle excursions are reported separately from `success`.

Run local tests with `python -m pytest -q tests/test_f1_unified_tracker.py`. The old-artefact test uses a temporary cut of the old ONNX's actor to drive the full 1,016-frame reference, then checks same-state interior agreement with the unchanged raw ONNX. The synthetic checkpoint test uses the actual D2 actor and requires the training dependencies listed above.
