#!/bin/bash
# GMR backup data (contract item 2: UMR needs SMPL-X npz; the remaining local locomotion sources are LAFAN1 BVH,
# for which no SMPL-X is available locally -> GMR retarget, then the SAME walk/run recipe + nine gates as the UMR data).
# usage: work/gmr_locomotion.sh   (writes work/gmr_pm/<group>/<clip>.npz = PartyMimic 50 Hz npz, recipe input)
set -u
cd ~/code/party_mimic_F
SRC=~/code/Beyondminic-Weilai-X1
OUT=work/gmr_pm
mkdir -p $OUT/lafan1_run $OUT/lafan1_walk work/gmr_csv
for f in run1_subject2 run1_subject5 run2_subject1 run2_subject4; do
  grp=lafan1_run
  [ -f $OUT/$grp/${f}_f1.npz ] && continue
  ( cd $SRC && ./.venv/bin/python tools_bvh_to_csv_f1.py --bvh_file downloads/lafan1/$f.bvh --output_file ~/code/party_mimic_F/work/gmr_csv/${f}_f1.csv --arm_relock c3.0_r0.92 --clamp_margin 0.06 2>&1 | tail -2 )
  .venv/bin/python tools/f1_csv_to_pm_npz.py --csv work/gmr_csv/${f}_f1.csv --out $OUT/$grp/${f}_f1.npz 2>&1 | tail -1
done
for f in walk1_subject1 walk1_subject2 walk1_subject5 walk2_subject1 walk2_subject3 walk2_subject4 walk3_subject1 walk3_subject2 walk3_subject3 walk3_subject4 walk3_subject5 walk4_subject1; do
  grp=lafan1_walk
  [ -f $OUT/$grp/${f}_f1.npz ] && continue
  ( cd $SRC && ./.venv/bin/python tools_bvh_to_csv_f1.py --bvh_file downloads/lafan1/$f.bvh --output_file ~/code/party_mimic_F/work/gmr_csv/${f}_f1.csv --arm_relock c3.0_r0.92 --clamp_margin 0.06 2>&1 | tail -2 )
  .venv/bin/python tools/f1_csv_to_pm_npz.py --csv work/gmr_csv/${f}_f1.csv --out $OUT/$grp/${f}_f1.npz 2>&1 | tail -1
done
echo GMR_DONE
