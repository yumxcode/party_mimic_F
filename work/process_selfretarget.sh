#!/bin/bash
# self-retargeted UMR npz -> PartyMimic 50 Hz -> walk/run recipe (w9) -> (gates are done by the library builder)
cd ~/code/party_mimic_F
for f in $(find work/UMR/umr_out/f1_selfretarget -name "*.npz" | sort); do
  rel=${f#work/UMR/umr_out/f1_selfretarget/}
  pm=work/umr_pm/$rel
  [ -f "$pm" ] || .venv/bin/python tools/f1_umr_to_pm_npz.py --npz $f --out $pm 2>&1 | tail -1
  out=work/umr_pm_rec/w9/$rel
  [ -f "$out" ] || .venv/bin/python tools/f1_walkrun_recipe.py --npz $pm --out $out --widen_deg 9 --smooth 11 2>&1 | tail -1
done
echo SELF_DONE
