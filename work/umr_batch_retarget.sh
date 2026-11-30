#!/bin/bash
# UMR self-retargeting batch (F1, neutral SMPL-X, correspondence c4eb7419e9) for the running gap.
# Runs inside work/UMR (Lee-Weather/UMR main@f1dd366 + local smpl/ assets/ output/ setup).
cd ~/code/party_mimic_F/work/UMR
PY=../umr_venv/bin/python
CFG=configs/weichai_f1_29_base.json
OUT=umr_out/f1_selfretarget
mkdir -p $OUT/accad_male2_running $OUT/accad_female1_running $OUT/cmu_run $OUT/cmu_walk
ACCAD=~/code/UMR_weilai/sample_data/ACCAD
CMU=~/code/X1_29_AMP/data/amass/CMU
run() { # group src stem short
  out=$OUT/$1/$4_weichai_f1_29.npz
  if [ -s "$out" ]; then echo "skip $4"; return; fi
  echo "=== $4 <- $2"
  $PY scripts/retarget_smpl_to_humanoid_surface_vector.py --config $CFG --data "$2" --seq-key "$3" --out "$out" --smplx-device cpu 2>&1 | grep -E "saved|Error|error|Traceback|human_height" | tail -3
}
# ACCAD Male2 running (C-series)
for f in $ACCAD/Male2Running_c3d/*.npz; do
  stem=$(basename $f .npz); case "$stem" in neutral_stagei|C20*|C23*|C24*|C25*|C26*) continue;; esac
  short=$(echo $stem | sed -E 's/_stageii$//; s/_-_/_/g; s/_/ /g' | awk '{print "M2_"$0}' | tr ' ' '_')
  run accad_male2_running "$f" "$stem" "$short"
done
# ACCAD Female1 running (run turns / back run / hop transitions; C2-C5 already in the UMR release)
for f in $ACCAD/Female1Running_c3d/*.npz; do
  stem=$(basename $f .npz); case "$stem" in neutral_stagei|C2_*|C3_*|C4_*|C5_*|C21*|C22*|C24*|C25*|C26*|C27*) continue;; esac
  short=$(echo $stem | sed -E 's/_stageii$//; s/_-_/_/g; s/\(_([0-9]+)\)/_\1/g; s/__/_/g' | tr ' ' '_' | awk '{print "F1_"$0}')
  run accad_female1_running "$f" "$stem" "$short"
done
# CMU runs / jogs / fast walks (SMPL-X stageii from the AMP line; human speeds x0.75 = robot)
for n in run_16_35 run_35_17 run_35_18 run_accM_C4 run_accM_C5 run_accF_C4 run_h4d_s1 run_h4d_s3 run_h4d_s4 08_01 08_03 08_06 08_08 08_09; do
  run cmu_run "$CMU/${n}_stageii.npz" "${n}_stageii" "CMU_${n}"
done
for n in 07_01 07_03 07_07 07_10 35_02 35_07 82_12; do
  run cmu_walk "$CMU/${n}_stageii.npz" "${n}_stageii" "CMU_${n}"
done
echo BATCH_DONE
