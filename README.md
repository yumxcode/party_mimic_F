# party_mimic_F — PartyMimic on the F1 29DOF humanoid (dance + walk + run motion tracking + MuJoCo sim2sim)

**2026-12-04 — velocity commands, walk/run switching and seamless mocap-clip switching (frozen tracker + external lightweight generator):**
`docs/survey_conditional_motion_generator.md` (survey / selection), `docs/reference_stream_interface.md` (50 Hz reference-stream interface; the baked
ONNX and the external-goal ONNX are frame-by-frame equivalent on 16 clips), `docs/cmd_data_record.md` (UMR e4ea1c0 inventory + gate record),
`docs/acceptance_plan_cmd.md` (gates), `docs/sim2sim_report_cmd.md` (results: delivered hybrid configuration 37/51 gate items, unpassed items listed),
`docs/cmd_usage.md` (how to drive it). Code: `tools/f1_export_stream_onnx.py`, `tools/f1_ref_stream.py`, `tools/f1_locogen.py` (+ `scripts/f1_locogen_train.py`,
`scripts/f1_locogen_gm.py`), `tools/f1_cmd_stream.py`, `tools/f1_cliploop_source.py`, `tools/f1_closed_loop.py`, `tools/f1_cmd_eval.py`, `tools/f1_ref_skate.py`,
`tools/f1_cmd_video.py`; timelines `data/testsets/cmd_timelines/`; videos `videos/cmd_hybrid_v1s_*.mp4` (delivered), `videos/cmd_hybrid_v3cpu_*.mp4`, `videos/cmd_v1e_cadfix_*.mp4`; generator `eval/locogen_v1s/locogen.onnx`.


**2026-12-11 — sim2real fix #2（舞蹈线，接下条；分支 `sim2real_fix2`，ucloud 训练）：** 针对真机的“轻微前漂 + 俯仰零偏敏感（重心冲前脚掌）”
与“木板轻微打滑”。先修回放工具（`tools/f1_sim2real_metrics.py` v2.1：带感知扰动时陀螺乘错坐标系、地面几何列表为空、足底速度坐标系、
`mj_setConst`）——**下一条里“姿态零偏 / 观测噪声 / real_proxy / CoM 后移必跌倒”的结论是该 bug 的伪影，旧包对这些扰动其实稳定；
俯仰零偏的真实表现是跟着零偏前倾 ≈1°/°、漂移随之增大**；并查明 A22 的无状态 IMU 倾斜 DR 从未进入策略观测。单变量对照
（12k it / 4096 envs / seed 0；CPU MuJoCo 部署图回放 v2.1 + 训练栈原生回放交叉核对）：奖励端根 xy 位置核在单次训练里锁住位移（−56 %）
但压不动滑移且单撑踝 +12 %；三项同改的 r2a 跟踪崩，单项隔离后查明是归一化滑移项本身（单独两档，占步奖励 1.4 %–2.0 % 与 3.8 %–4.2 %：滑移速度 −13 % / −33 %，
滑移距离不降，joint_err +23 % / +33 %、held-out 平贴率 64/54、54/54）；只收小偏心 DR（`dr_v1_lite`）三种子下与旧包配置在 12 项指标上全部无可分辨差别。
倾斜 DR 进观测从零训练能消除零偏响应（前倾增益 −1.0 → −0.1 °/°）但 held-out 平贴率不过门（±2° 77.1/49.8，±1° 89.6/100）；短程微调（3k it）
自 F3 s0 的三次过门 2/3，前倾增益 −0.78 / −0.77 / −0.78——**按事先写定的三种子判据，这是本轮唯一超出种子范围的改善**。
**三种子结论（2026-12-12，每个配置 3 个训练种子）**：前漂与木板打滑**没有可复现的修复**——旧包配置、D、F3、FT2 微调的 A1–A5 通过次数是
2/3、1/3、2/3、2/3，没有一个配置的过门可复现（连基线自己也是）；D、F3 相对旧包 12 项指标 0 项有差别，FT2 只有前倾增益 1 项。
**交付（seed 0 的训练产物，均过 A1–A5）**：`deliver/deploy_kit/f1_dance_drlite_a50_s0_ucloud/`（D：与旧包无可分辨差别，只作回退）与
`deliver/deploy_kit/f1_dance_drlite_k1_t1ft_a50_s0_ucloud/`（FT2：带唯一复现机制的试验包，建议与旧包做真机 A/B 并先量 IMU 零偏）。
滑移的构成已查清：力加权滑移的 82–88 % 是参考摆动时机器人脚没抬起来、贴地拖行（参考抬脚只有 4.6–5.3 cm 且触地期间脚在平移），要根治应先改参考的抬脚高度。
针对该构成设计的抬脚净空项（SC1）与触地前脚速项（TD2）也已评估，都不降滑移（报告 §7.3）；报告 §10 末尾有上真机的 A/B 建议。未解决：前漂、木板打滑、双撑 4 Hz 微晃；过门在 12k it 预算下本身不可复现。视频 `videos/f1_sim2real_fix2_A22_vs_*_{nominal,fric0.4,pitch-0.5}.mp4`；
报告 `docs/sim2sim_report_fix2.md`（三种子结果见 §9.9.2）；训练日志与 checkpoint `deliver/sim2real_fix2_train/`。

**2026-12-10 — sim2real gap 闭环（舞蹈线，ucloud 训练；gradmotion 不可用）：**（勘误 2026-12-11：本段里带感知扰动的“跌倒”结论来自回放工具的陀螺坐标系 bug，见上一条与 `docs/sim2sim_report_fix2.md` §2。）对已部署的 `f1_dance_v6b_s0` 做三类 gap 的
DR + 踝 action_scale 改进：`src/partymimic/f1/f1_constants.py` 的 `dr_v1`（接触 solref、PD/armature/damping/**力矩限幅**、
质量/CoM、关节零偏、观测噪声、无状态 IMU 倾斜/零偏；动作延迟保留基线 1–4 子步；观测延迟未训练）+ 踝
action_scale **x0.5（0.5039/0.6067 rad）**；选定舞蹈 `dance2_subject4_6300_6450`（4.98 s、10 步、单撑 70.7 %、
真实腾空 1.6 %、九门全过）导出 deploy ONNX。结果（CPU MuJoCo，ucloud）：nominal joint_err 0.0540 → **0.0445**、
踝力矩 9.99 → **8.26 N·m**、双撑踝误差 0.0887 → **0.0574**；双撑 wy_std 0.390 → 0.374（−4 %），4 Hz 频带在该片段为 10–12 段 ≤0.2 s 碎片、不可判定（连续带通 −4.5 %）；**com_body 局部 −3 cm（全身 CoM ≈−0.56 cm）后仰测试旧策略 74 帧跌倒，交付策略
249/249 完成，整段 pitch_rel 7.58° → 1.52°、com_x_rel +6.81 → −0.82 cm；但用户口述的全身 +2.6–3.2 cm 未覆盖：全身等效扫描 1.5/2.6/3.2 cm 下交付策略分别在 125/80/87 帧跌倒**；双撑 wy_std 仅 0.390 → 0.374。未解决：
观测延迟已训练（dr_v1_delay，eager 采集 12k it）：dance1 单撑 −4.6 %，但 real_proxy d=1 仍跌倒（53/93 vs 62/76），延迟不是唯一限制；
real_proxy 压力测试仍跌倒、双撑 wy_std 仅 −4 %（4 Hz 频带不可判定）、腾空相为 60–80 ms 碎帧（多腾空片段复测仍无一致缩小）、
**用户量级 CoM：dr_v2 连杆 CoM ±0.17 m 证伪；dr_v3 躯干 payload（≤6 kg、±0.21 m ⇒ 全身 ±3.3 cm）在 dance1 上单撑 −9.6 %、覆盖 0.56–2.6 cm，但 3.2 cm 跌倒；选定舞蹈 0.56–3.2 cm 全跌倒。gap #3 仍 blocked：需确认 CoM_x 定义与部署目标（dance1 vs 选定舞蹈）**。交付包
`deliver/deploy_kit/f1_dance_dr_v1_a50_s0_ucloud/`，对照 `f1_dance_dr_v1_s0_ucloud/`；视频
`videos/f1_sim2real_dance2_6300_6450_{old,new}.mp4`；报告 `docs/sim2sim_report.md` §12。

PartyMimic (Roboparty, MIT) adapted to the NIO F1 29DOF humanoid, trained on retargeted dance (LAFAN1
via GMR) and walk/run (UMR F1 data + walk/run recipe) libraries on the gradmotion platform, and replayed
in plain MuJoCo. Dance line: `docs/sim2sim_report.md`. Walk/run/unified line: `docs/sim2sim_report_walk_run.md`.

```
src/partymimic/f1/f1_constants.py   RobotSpec for F1: MJCF joint order, tracked bodies, PD gains, action scale
assets/f1/f1_party.xml               physics-only training MJCF (8 foot contact spheres, no meshes)
assets/f1/f1_party_vis.xml           same + vendor visual meshes (rendering; needs F1_29DOF/mjcf/meshes)
data/motions/f1/*.npz                49 dance clips (232 s, v6 recipe, all nine gates pass) + manifest.json  (dance line, unchanged)
data/motions/f1_walk/, f1_run/      walk 70 clips / 381 s, run 33 clips / 115 s (UMR F1 data, walk/run recipe v7); *_w9recipe = v1 archive
data/motions/f1_all/                unified library = walk 70 + run 33 + dance 49 = 152 clips
data/testsets/f1_walk_accept|f1_run_accept|f1_dance_accept/, f1_walk_holdout|f1_run_holdout|f1_holdout/   acceptance and held-out clips (references)
data/umr_f1/                         UMR F1 retargeted data (210 clips at e4ea1c0, Lee-Weather/UMR; not in git) + self-retargeted outputs under work/
data/motions/f1_walk_cmd/, f1_run_cmd/   cmd-generator libraries from the 81 new UMR clips (walk 133 clips / 2013 s, run 13 / 56 s; unchanged recipe + nine gates)
data/motions/f1_v5recipe/, f1_v6_14clips/   archived earlier libraries (v5 GMR only; v6 14-clip set)
tools/f1_flatten_feet.py             v6 recipe: stance-sole flatness compression on a v5 CSV (ankle-only)
scripts/f1_train.py                  gradmotion bootstrap: clone PartyMimic, add F1, uv sync, train, export ONNX (--motion_dir, --export_dirs)
scripts/f1_ckpt_export.py            native evaluation of periodic checkpoints + ONNX export from the best (training-side selection)
scripts/f1_native_eval.py           per-step native mjlab replay of a checkpoint on given clips (cross-check)
tools/build_f1_party_mjcf.py         derive the two MJCFs from the vendor f1_serial.xml
tools/check_motion_f1.py             the nine F1 retargeting gates (from Beyondminic-Weilai-X1)
tools/f1_gate_windows.py             per-frame metrics + nine-gate window selection
tools/f1_build_library.py            CSV window -> lift -> resample 50 Hz -> PartyMimic npz
tools/f1_csv_to_pm_npz.py            single CSV -> PartyMimic npz (with an FK sole check)
tools/f1_umr_to_pm_npz.py            UMR qpos (URDF order) -> PartyMimic npz (MJCF order, 50 Hz)
tools/f1_walkrun_recipe.py          walk/run recipe: arm clean-up, hip-roll abduction 9 deg, per-frame root plant, stance flattening (v7)
tools/f1_build_walk_run_library.py  recipe output -> nine gates -> sliding-window library (walk / run, speed envelope)
tools/f1_gait_metrics.py            slip / clearance / cadence / flight / speed metrics on a rollout
tools/f1_acceptance_walk_run.py    pre-registered walk W1-W9 / run R1-R9 gates (docs/acceptance_plan_walk_run.md)
tools/f1_sim2sim.py                  MuJoCo (CPU) sim2sim of an exported ONNX policy
tools/f1_render_compare.py           reference | policy comparison video
docs/                                data requirements, gates, acceptance plan, reports
```

## Reproduce

### 1. Retarget (LAFAN1 BVH -> F1 CSV)
Needs the Beyondminic-Weilai-X1 checkout (GMR + its F1 IK config):
```bash
python tools_bvh_to_csv_f1.py --bvh_file downloads/lafan1/dance2_subject1.bvh \
    --output_file work/retarget_csv/dance2_subject1_f1.csv \
    --arm_relock c3.0_r0.92 --clamp_margin 0.06 --stance_widen 0.075
python tools/f1_flatten_feet.py --csv work/retarget_csv/dance2_subject1_f1.csv --out work/retarget_csv_flat/dance2_subject1_f1.csv  # v6
python tools/f1_gate_windows.py --csv work/retarget_csv_flat/dance2_subject1_f1.csv \
    --out work/gate_flat/dance2_subject1_w150.json --win 150 --stride 75
python tools/f1_build_library.py --plan work/library_plan_v6b.json --out_dir data/motions/f1   # plan: docs/library_plans/library_plan_v6b.json
```

### 2. Train (gradmotion, image BJX00000396 / V000452, 1x RTX 4090D 24 GB)
Repo `https://github.com/yumxcode/party_mimic_F.git`, start script
```
gm-run party_mimic_F/scripts/f1_train.py --smoke_then_full --iterations 12000 --num_envs 4096 --seed 0 --tag f1_dance_v6b_s0
```
The bootstrap clones upstream PartyMimic at `main`, copies in `src/partymimic/f1`, `assets/f1`,
`data/motions/f1`, `data/testsets/f1_holdout`, applies the backward-compatible patches of
`tools/patch_partymimic.py` (feet bodies, eager-collect switch), runs `uv sync --frozen`, disables the two
CUDA-graph captures that need conditional graph nodes (the 4090D hosts run a CUDA driver < 12.4: mjlab's
own capture and MuJoCo-Warp's conditional solver loop, the latter via `opt.graph_conditional=False` as
mujoco_warp's driver check recommends), runs a 2-iteration smoke (falling back to an eager collection step
if the collection-graph capture still fails), trains, exports one ONNX per clip and publishes checkpoints
(every 2000 iterations / 20 min), ONNX files and `train_log.csv` to `/workspace/output` as `.pt`.
Progress and the gradmotion task ids are kept in `PROGRESS.md`.

### 2b. Walk / run / unified (gradmotion)
```
gm-run party_mimic_F/scripts/f1_train.py --smoke_then_full --iterations 12000 --num_envs 4096 --seed 0 --tag f1_all_s0 --motion_dir data/motions/f1_all --export_dirs data/testsets/f1_dance_accept,data/testsets/f1_walk_accept,data/testsets/f1_walk_holdout,data/testsets/f1_run_accept,data/testsets/f1_run_holdout
gm-run party_mimic_F/scripts/f1_ckpt_export.py --urls_b64 <ckpt urls> --tag f1_all_s0 --clip_specs <dir:clip,...> --copy_dirs <dirs> --motion_dir data/motions/f1_all --select best   # training-side checkpoint selection (plan rev v2)
```
Per-skill tags: `f1_walk_v7_s0` (data/motions/f1_walk), `f1_run_v7_s0` (data/motions/f1_run). Data pipeline:
`work/download_umr_f1.sh` -> `tools/f1_umr_to_pm_npz.py` -> `tools/f1_walkrun_recipe.py --widen_deg 9 --smooth 11 --pitch_thr_deg 3 --roll_thr_deg 2 --factor 0.1` ->
`tools/f1_build_walk_run_library.py --recipe_dir ... --holdout ...`; self-retargeting with UMR: `work/umr_batch_retarget.sh`.

### 3. MuJoCo sim2sim and the pre-registered acceptance (A1-A5; walk W1-W9 / run R1-R9)
```bash
# downloaded ONNX files renamed to <tag>_<clip>.onnx in one directory (see PROGRESS.md)
python tools/f1_acceptance.py --onnx_dir eval/f1_dance_v6b_s0 --tag f1_dance_v6b_s0 --out eval/f1_dance_v6b_s0/acceptance
python tools/f1_sim2sim.py --onnx eval/f1_dance_v6b_s0/f1_dance_v6b_s0_dance1_subject3_255_706.onnx --out eval/x.npz --json eval/x.json
python tools/f1_render_compare.py --rollout eval/f1_dance_v6b_s0/acceptance/dance*.npz --out videos/f1_dance_v6b_compare.mp4 --stride 2 --quality 7
# walk / run gates (plan docs/walk_run_accept_clips.json, references v7):
python tools/f1_acceptance_walk_run.py --onnx_dir eval/f1_all_s0/ckpt8k --tag f1_all_s0_ckpt8k --plan docs/walk_run_accept_clips.json --skill walk --ref_dir data/testsets/f1_walk_accept --ref_dir data/testsets/f1_walk_holdout --out eval/f1_all_s0/ckpt8k/acceptance_walk
python tools/f1_acceptance_walk_run.py ... --skill run --ref_dir data/testsets/f1_run_accept --ref_dir data/testsets/f1_run_holdout --out eval/f1_all_s0/ckpt8k/acceptance_run
python tools/f1_render_compare.py --rollout eval/f1_all_s0/ckpt8k/acceptance_walk/*.npz --out videos/f1_all_compare_walk.mp4 --stride 2 --quality 6 --w 480 --h 480 --follow --dist 2.3 --azimuth 135
```
`tools/f1_sim2sim.py` rebuilds the training physics (mjlab actuators with the F1 armature/effort limits,
ground plane, MujocoCfg) and the observation of `partymimic.mdp.MDP.obs`; a replay in PartyMimic's own
simulator (`scripts/f1_native_eval.py`, `tools/f1_native_compare.py`) agrees with it to <0.003 rad.

## Status (2026-11-30): walk / run / unified tracker

* **Unified tracker `f1_all_s0`** (gradmotion TASK_20261130_129: walk v7 70 + run v7 33 + dance v6 49 = 152 clips,
  12k it / 4096 envs, seed 0; judged at the training-side-selected **ckpt 8000**, TASK_20261130_140) on the
  pre-registered gates (CPU MuJoCo, thresholds unchanged): **dance A1-A5 4/4 (no regression vs f1_dance_v6b_s0),
  walk W1-W9 2/6 (trained 2/4, held-out 0/2), run R1-R9 0/6.** No fall in any clip, hip-roll adduction 0 %.
  Walk gaps: fast-walk foot flatness 82-85 % (< 90), mid-stance slip p90 17-42 cm on turning / 0.17 m/s slow
  walking, slow-walk cadence 0.44x. Run gaps: no flight phase (0-3 % vs references 8-33 %), flatness 60-89 %,
  slip on turning / backward runs, held-out jog speed 1.24 vs 1.47 m/s. Per-skill policies give the same
  picture (walk v1 / v7 2/6, run v1 / v7 0/6).
* Data: UMR F1 data (129 clips) 0/129 through the nine gates raw -> walk/run recipe (hip-roll abduction,
  root plant, stance flattening) + 42 self-retargeted clips (UMR on CPU) -> walk 70 / 381 s, run 33 / 115 s
  (~87 s travelling run, below budget). GMR not needed for walk/run. Recipe costs: no heel-toe roll,
  stance +14 cm wider, wrist x0.8. Gate tables: `docs/retarget_gate_table_walk_run.md`.
* Training-side finding: PartyMimic's default `--v_guard 5` locked the critic permanently after a v_loss
  spike (run v1 @4.5k, unified @~9k); handled by training-side checkpoint selection (plan rev v2), fix not
  tested. Native mjlab evaluation (152 clips, 0 failures) and per-step replay agree with the CPU MuJoCo replay
  on falls; gate metrics are only available on CPU MuJoCo.
* Videos: `videos/f1_all_compare_{walk,run,dance}.mp4`, `videos/f1_{walk,run}_v7_compare.mp4`.
  Report: `docs/sim2sim_report_walk_run.md`; plan: `docs/acceptance_plan_walk_run.md`.
* **Restart after the completeness audits (2026-11-30 pm)**: the absent run flight phase is a data-recipe
  artifact - the v7 root-grounding step (plant) flattens the ballistic arcs of the run references (final
  library: 23/104 flight arcs ballistic, a_z median -5.0; the raw UMR inputs are ballistic, -9.0).
  Single-variable fix `--plant_flight bridge_final` (ballistic root arc detected on the FINAL pose's flight
  runs) -> `data/motions/f1_run_e1b` (33 clips, same windows as v7): 99/104 arcs ballistic, 29/30 on the
  references (data gate `work/data_gate_run_refs.json`); the earlier `bridge` mode (E1) was misaligned
  with the final flight runs (61/139) and `flatten_pad 0` did not help. Upstream PartyMimic pinned to
  8ee9894 (`f1_train.py --pm_commit`; E8/E9 actually ran on the moved main 0897936 because the shallow-clone checkout failed silently — fixed by a HEAD assertion, E10 reruns the 244 config on the pinned commit). Trained so far (historical candidates): E3 (E1 library,
  TASK_20261130_181) and E6 (unified, TASK_20261130_295) reproduce flight on trained run clips (5-7 %);
  E2 (`--v_guard 0`) changes nothing; E4 (no-plant walk library) is worse (plant is a necessary step).
  Run tracker on the validated e1b library (E3b, TASK_20261130_320): flight on 2/4 trained run clips
  (R9 4.5 / 5.6 %), R4/R6 unchanged -> 0/6. GMR backup data (contract fallback; UMR needs SMPL-X, the
  remaining local sources are LAFAN1 BVH): 4 LAFAN1 run clips -> 15 s segments -> same recipe -> nine gates:
  6/24 segments (46 s) -> `data/motions/f1_run_e1g` 39 clips / 161 s (travelling run 137 s >= budget).
  **Unified candidate on the validated pipeline: `f1_all_e6b_s0`** (TASK_20261130_339, walk v7 70 + run e1g 39
  + dance 49; judged at the training-side-selected ckpt 8000, TASK_20261201_004): dance 4/4, walk 2/6, run 0/6
  (no flight at the selected checkpoint; last.pt 1/4). Walk/run gates remain unmet; videos
  `videos/f1_all_e6b_compare_*.mp4`. Report §9.8-9.9.

* **User decision B (2026-12-01: "running needs roll, data and gates may change")**: acceptance plan rev v4
  (W4/R4 = loaded-phase flatness at 15/10 deg >= 90 % + roll-excursion ratio policy/ref in [0.5, 1.5]; gate 7
  loaded mode for walk/run libraries), calibrated on final references (`work/flatness_calib.json`: raw 70/67 %,
  bounded-roll recipe 100 %). New libraries `data/motions/f1_walk_roll` (70 / 391 s) and `f1_run_roll`
  (49 / 213 s, travelling run 189 s, 17 GMR LAFAN1 segments). Historical policies re-judged under v4: loaded-phase
  flatness 93-100 % but roll ratio 2.9-5.9x their flat references -> 0/6 and 0/6 under v4 (2/6 and 0/6 under the v7 flatness口径). Push went through the GitHub REST API (`work/api_push.py`; github.com git transport is unreachable from the sandbox).
  **E7 trained on the roll libraries (2026-12-01, plan rev v4, judged at the training-side-selected checkpoint)**:
  run `f1_run_roll_s0` (TASK_20261201_046, ckpt 8000) **0/6** - loaded-phase flatness 85-100 % but roll ratio 1.9-3.5x
  (the policy performs a full heel-toe roll of ~30 deg against references compressed to 10-18 deg) and flight 0-2.7 %;
  walk `f1_walk_roll_s0` (TASK_20261201_047, ckpt 12000) **1/6** - `Male2_B10_turn_left_45` passes all gates, B3 fails only
  the cadence gate (a 3 cm contact-threshold segmentation artifact); unified `f1_all_roll_s0` (TASK_20261201_048, ckpt 4000)
  **dance 4/4, walk 0/6, run 0/6** (same at last.pt). Zero-budget diagnostics (report §10.7): the roll-ratio gate is
  reachable at the tracker's noise level (perturbed reference 12/12) but tolerates only ~5-6 deg of systematic landing /
  toe-off tilt; references that pass gate 7 roll <= ~18 deg while the policy rolls ~30 deg, and keeping the raw edge roll
  (recipe `--loaded_only`) fails gate 7 on 10/12 clips -> the roll-ratio upper bound and gate 7 cannot both be met on these
  sources (user decision pending, see report §10.7). Videos `videos/f1_all_roll_sel4k_compare_{walk,run,dance}.mp4`,
  `videos/f1_walk_roll_compare_walk.mp4`, `videos/f1_run_roll_ckpt8k_compare_run.mp4`. Report §10.6-10.7.
* **Scope narrowed by the user (2026-12-01: "only walking and dancing, no running") -> acceptance plan rev v5**: gates = dance A1-A5 +
  walk W1-W9 (R1-R9 historical); door 7 and W4 share the same loaded window (first 15 % / last 25 % excluded, 15/10 deg);
  roll-ratio upper bound 1.5 -> 2.5 (calibrated: policy landing roll 22-44 deg regardless of the reference, door-7-admissible
  references roll <= 22 deg, D1 noise +-0.3); W7 unchanged (2 cm contact-threshold sensitivity reported). Final walk + dance
  candidate **`f1_all_wd_s0`** (TASK_20261201_244, selected ckpt 12000): **dance 4/4, walk 1/6** (LAFAN_walk passes all gates);
  walk-only replicate `f1_walk_roll_s1` (TASK_20261201_245, selected ckpt 10000): walk 2/6 (B10, LAFAN_walk). Remaining walk
  gaps: W6 stance slip p90 on turns / slow walks (15-45 cm vs 12 cm) and the W7 cadence-counting artifact at the 3 cm contact
  threshold; the roll-ratio term is within band on every clip under v5. Native mjlab cross-check TASK_20261201_308: 10/10 no
  termination. Videos `videos/f1_all_wd_last_compare_{walk,dance}.mp4`, `videos/f1_walk_roll_s1_compare_walk.mp4`. Report §10.10.
* **Training-side levers on the W6 slip gap (report §10.11)**: contact_reward 1.0 (TASK_20261201_334), std_scale 0.25 (335),
  24k iterations (374, selected ckpt 16000), upstream pin 8ee9894 (393, after fixing a silent shallow-clone checkout that had put
  E8/E9 on the moved main 0897936) and a 244 replicate (387) all give dance 4/4 + walk 1/6; the B10 turn slip (44-46 cm) is a
  systematic skipped in-place step of the unified policies (walk-only policies pass it). The gradmotion account pool was emptied
  on 2026-12-02, so the E10/E8r checkpoint selections and further trainings could not run at that point.
* **Reference version v6 + observation-history lever (2026-12-02, report §10.12)**: the slow-walk held-out reference was
  rebuilt with the stance foot-lock IK (nine gates pass, W6 ref 0.25/0.45 cm) and registered as rev v6; the turn held-out
  reference cannot be rebuilt within the nine gates (its W6 p90 33.6 cm is accepted as unreachable by user decision).
  With accounts 90/91: E10 (pinned 8ee9894) selected ckpt 8000 -> dance 4/4, walk 1/6 (native 098 consistent); **E11a
  `--hist 20` (TASK_20261202_053, selected ckpt 10000, pinned 8ee9894) -> dance 4/4, walk 2/6 — the 45° turn clip passes all
  gates for the first time in a unified model (W6 6.4 cm). Final walk + dance candidate: `f1_all_wd_h20_s0`.** Remaining gaps:
  B3 cadence-counting artifact (W7 ratio 1.36), B5 slip 17.7 cm, held-out slow walk (slip/flatness/cadence), held-out turn W6.
  Videos `videos/f1_all_wd_h20_sel10k_compare_{walk,dance}.mp4`. Follow-ups E11b (`--hist 20 --std_scale 0.25`, TASK_20261202_397:
  dance 4/4, walk 2/6, same count with the pass set shuffled) and E11c (`--goal_frames 20`, TASK_20261202_398: dance 4/4, walk 1/6) were
  both falsified -> the final walk + dance candidate stays `f1_all_wd_h20_s0`. Sim2real checkpoints of the three video policies
  (`f1_all_e6b_s0`, `f1_all_s0`, `f1_dance_v6b_s0`) are in `deliver/sim2real_policies/`.
* **Final deliverable (user accepted, 2026-12-02, report §10.13)**: walk + dance unified tracker `f1_all_wd_h20_s0`
  (TASK_20261202_053, selected ckpt 10000) — dance A1-A5 4/4, walk W1-W9 2/6; the four unpassed walk items are listed
  as unpassed (B3 cadence ratio 1.36, B5 slip 17.7 cm, held-out slow walk, held-out turn W6 unreachable by its reference).

## Dance line status (2026-11-28)

* **Final: the pre-registered dance acceptance (docs/acceptance_plan.md, A1-A5 on CPU MuJoCo sim2sim) PASSES
  4/4 clips for `f1_dance_v6b_s0`** (gradmotion TASK_20261128_111: 12k it / 4096 envs, 49-clip / 232 s
  v6 library, seed 0; replicated from scratch with seed 2, TASK_20261128_134, also 4/4; the seed-0
  checkpoint gives the same gates in PartyMimic's own simulator, mjlab, joint diff < 0.002 rad). No fall in any clip (A1); local body error 9.0 / 8.9 / 8.3 mm trained, 37.2 mm
  held-out (limits 50 / 80); joint error 0.033-0.053 rad (limit 0.20); foot flatness 97.7/97.3,
  98.3/98.9, 100/100, held-out 100/100 % (limit 90); hip-roll adduction <= 0.54 % (limit 3).
  Thresholds were never changed. Video: `videos/f1_dance_v6b_compare.mp4`. Report: `docs/sim2sim_report.md` §11.
* Read with it: (1) the references of the 4 acceptance clips are the **v6 re-retargeted** motions
  (stance soles flattened; user-authorized option b after the v5-reference result below); under the
  original v5 references the same gates still give 3/4. (2) The identical configuration passes on
  **2 of 3 seeds**: seed 1 fails (falls at frame 145/149 of the 3 s clip, A1) although its other 3
  clips pass; the delivered policy is seed 0. (3) With the v6 references but only the 14-clip /
  85 s library the held-out clip failed A4 (71.9/81.0 %); enlarging the library to all 49 nine-gate
  windows closed it.
* v5-reference history (all kept in the report): `f1_dance_v1` (12k it) and `f1_dance_v2_36k` (diverged
  after ~33k; its 26k checkpoint equals v1) pass 3/4 clips; `dance1_subject3_255_706` fails A4 (right-foot
  flatness 86.4 % < 90 %, reference itself 93.7 %). Single-variable follow-ups, all 3/4: seed 1 -> 86.4 %,
  `--contact_reward 0.25` -> 84.7 %, training on the 8 clips with both feet >= 85 % flat -> 87.1 %. Native
  mjlab replay agrees with the CPU MuJoCo replay (86.1 %, <0.003 rad).
* Retargeting gates (nine gates, thresholds unchanged): all 49 library clips + the held-out clip pass
  (`docs/retarget_gate_table.md`); v5 tables in `docs/retarget_gate_table_v5.md`.
* Details, per-gate numbers, the training-task ids and all disclosures: `docs/sim2sim_report.md`.
  Resumption notes and task ids: `PROGRESS.md`.
