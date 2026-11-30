#!/bin/bash
# apply the walk/run recipe to all UMR clips (except dance / getup / kick), then run the nine gates
# usage: run_recipe_all.sh <widen_deg> [outdir-suffix]
cd ~/code/party_mimic_F
W=${1:-7}
SUF=${2:-w$W}
for f in $(find data/umr_f1 -name "*.npz" | grep -v "lafan1_dance\|hiphi_getting_up\|omnicontact_kick" | sort); do
  rel=${f#data/umr_f1/}
  out=work/umr_pm_rec/$SUF/$rel
  if [ ! -f "$out" ]; then
    .venv/bin/python tools/f1_walkrun_recipe.py --npz work/umr_pm/$rel --out $out --widen_deg $W --smooth 11 2>&1 | tail -1
  fi
done
for f in $(find work/umr_pm_rec/$SUF -name "*.npz" | sort); do
  rel=${f#work/umr_pm_rec/$SUF/}; rel=${rel%.npz}
  gj=work/umr_pm_rec/$SUF/_gates/$rel.json
  if [ ! -f "$gj" ]; then mkdir -p $(dirname $gj); .venv/bin/python tools/check_motion_f1.py --npz $f --json_out $gj > /dev/null 2>&1; fi
done
echo RECIPE_DONE
