# Ground-anchored H10 contact phase (experimental design)

`python3 tools/f1_unified_ground_phase.py < frame.json` probes one reference tick
locally, without Torch, ONNX or simulation. `frame.json` has exactly `goal` (the
unchanged flat 730-vector) and `ref_root_z` (one finite float32-representable
number, current reference root world z in metres). The result is ten left/right
sole heights and ten left/right/flight feature triples, in `f+1..f+10` order.
This is a feature prototype, not a policy artifact or a gate result.

## Wiring once the D2 runtime can verify it

1. **Model/checkpoint:** Add `reference_contact_phase=sole_ground_z_v1` as an
   explicit experimental tag in checkpoint `args`, with an opt-in PPO flag.
   Strict-load only the corresponding H10 actor for this tag. For a controlled
   rerun start with the same vanilla H10 parent as the proxy trial, frozen, and
   the same `30 → 32 → 29` zero-output-initialized residual, seed, PPO settings
   and reward. Do not reinterpret the old proxy checkpoint. Forward the 730
   goal unchanged to the parent. In the phase branch reuse `sole_height(goal)`
   and use `relative_height + ref_root_z[:, None, :]` for clearance over the
   D2 flat plane at `z=0`, instead of subtracting the window minimum. Keep the
   same 25 mm / 10 mm height sigmoid, 0.25 m/s / 0.10 m/s speed sigmoid,
   adjacent-row absolute speed with repeated last interval, and product of
   support absences for flight. This is geometry, not measured contact; the
   3 cm dual-clearance diagnostic is not a training label or a new gate.
2. **PPO:** Gather `motion.root_p[f, 2:3]` at the *same* `env.f` as
   `motion.goal(f, K)`, before step/reset. Store it separately in the rollout
   beside the 730 goal. Use that stored scalar at the matching indices for
   actor updates and KL rechecks. Keep the critic, normalization, bootstrap,
   reward and D2 parent observation/goal widths unchanged. Do not use sim root
   z, full-reference FK, contacts, or per-clip/window ground estimates.
3. **Export and fixed replay:** Export a separate, tagged graph ABI (proposed
   `f1_d2_external_goal_ground_z_v1`) with float32 `obs_history [1,10,99]`,
   `goal [1,730]` and `ref_root_z [1,1]`. Verify both tag and exact I/O schema;
   opt in only from fixed replay/suite. Feed `d["root_p"][f, 2]` to both ONNX
   and Torch from the same frame as `S.goal_at(d, f)`, including frame 0,
   clamped lookahead and the final inference-only tick. Record the actual
   scalar fed so parity can be checked for every frame. Require matching
   checkpoint tag/hash for parity. No default/sentinel height, two-input
   fallback, padding guess, or changes to the legacy graphs.
4. **Verify before running the arm:** Use the same reference samples in both
   pipelines. Start with native 50 Hz only. `MotionLib` currently interpolates
   even native files while `load_reference` preserves native positions; add
   an experimental native-sample path if needed to make current z exactly
   identical. Check float32 equality of this scalar for every shared frame
   (including clip edges and reset indices), goal parity to existing tolerance,
   nonzero-residual Torch/ONNX parity at distinct heights, and frozen-parent
   zero-residual parity. Then use the same unprojected fixed rows and unchanged
   gates as the proxy arm. Keep live/command and legacy loaders fail-closed
   for the new ABI; do not wire live as part of this experiment.

The standalone probe uses the pinned XML and float32 inputs with double-precision reference math.
Run its tests with `python3 -m unittest discover -s tests -p 'test_f1_unified_ground_phase.py'`.

## Height-only policy follow-up

The implemented arm drops the speed sigmoid as well as the window minimum.
It has a distinct checkpoint tag `reference_contact_phase=sole_ground_z_height_only_v1`
and graph ABI `f1_d2_external_goal_ground_z_height_only_v1` with the three inputs above.
The probe retains its original speed-gated calculation. With the D2 environment:

- Start PPO from the vanilla H10 checkpoint with `--ground-height-phase`; keep the
  baseline PPO settings. Training requires native 50 Hz clips with at least two samples.
- Export normally with `tools/f1_unified_export.py --ckpt ... --out ...`; the checkpoint tag selects the graph.
- Pass `--ground-height-phase` to `tools/f1_unified_run.py` or `scripts/f1_unified_fixed_suite.py`.
  Replay requires native 50 Hz and records the supplied scalar as float32 `ref_root_z [N,1]`.
  Use the matching checkpoint for same-input parity; `tools/f1_unified_parity.py` also requires the flag.
  Ankle projection, legacy audit and live/command replay are not part of this ABI.
