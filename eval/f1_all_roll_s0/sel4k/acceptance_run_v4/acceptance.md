# Sim2sim acceptance — f1_all_roll_s0_sel4k (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 13.5 (50) | 0.034 | 95.2/100.0 (90) (roll x3.17) | 0.00 | 0.4/1.0 (ref 3.2/4.3) | 0.109 | 10.977356628172771 / 13.5 (40mm) | 1.35/1.35 | 1.31/1.64 | 0.0/17.6 | R4,R8,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 18.5 (50) | 0.046 | 100.0/80.4 (90) (roll x1.79) | 0.00 | 0.8/4.5 (ref 3.9/8.8) | 0.216 | 6.1500208030277035 / 7.7 (40mm) | 1.30/1.30 | 1.39/1.75 | 1.3/5.2 | R4,R8,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.4 (50) | 0.028 | 91.8/97.7 (90) (roll x2.33) | 0.00 | 1.3/6.3 (ref 3.2/5.2) | 0.156 | 4.3311845281503745 / 8.3 (40mm) | 1.30/1.04 | 1.29/1.40 | 1.0/6.7 | R4,R7,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.1 (50) | 0.034 | 92.6/88.0 (90) (roll x2.02) | 0.00 | 1.6/45.0 (ref 3.2/22.0) | 0.054 | 6.504517651386877 / 8.6 (40mm) | 1.06/0.94 | 1.08/1.22 | 1.4/10.8 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 16.0 (80) | 0.031 | 98.5/97.3 (90) (roll x1.92) | 0.00 | 1.5/3.1 (ref 3.4/7.5) | 0.159 | 5.377318596603401 / 7.6 (40mm) | 1.12/1.12 | 1.26/1.47 | 0.0/6.2 | R4,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 20.0 (80) | 0.043 | 96.5/88.3 (90) (roll x2.69) | 0.00 | 19.0/48.9 (ref 2.1/4.0) | 0.521 | 5.26337769343104 / 7.5 (40mm) | 1.61/1.61 | 1.68/1.97 | 0.0/12.3 | R4,R6,R9 ✗ |
