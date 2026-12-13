# Sim2sim acceptance — f1_all_wd_ss25_s0 (MuJoCo CPU, A1–A5 of docs/acceptance_plan.md)

Stance run length for A4: 8 frames @ 50 Hz (= 5 frames @ 30 fps). Overall: **PASS**

| clip | kind | frames | A1 fall | A2 local err mm (limit) | A3 joint err rad (limit) | A4 flat % L/R (limit) | A5 adduct % (limit) | pass |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | trained | 750/750 | no | 8.0 (50) | 0.0267 (0.2) | 98.6/98.9 (90) | 0.00 (3.0) | ✓ |
| dance2_subject1_352_795 | trained | 737/737 | no | 7.7 (50) | 0.0279 (0.2) | 98.7/99.2 (90) | 0.00 (3.0) | ✓ |
| dance2_subject4_2835_2925 | trained | 149/149 | no | 7.5 (50) | 0.0306 (0.2) | 100.0/100.0 (90) | 0.00 (3.0) | ✓ |
| dance2_subject3_300_450 | held-out | 249/249 | no | 31.4 (80) | 0.0452 (0.2) | 94.6/100.0 (90) | 0.00 (3.0) | ✓ |

A4 stance frames per clip (gate 7 sample size, minimum 10): dance1_subject3_255_706: 739/743; dance2_subject1_352_795: 706/721; dance2_subject4_2835_2925: 149/149; dance2_subject3_300_450: 239/249

A4 with the checker's default stance run (5 frames @ 50 Hz, sensitivity only): dance1_subject3_255_706: 98.7/98.9; dance2_subject1_352_795: 98.7/99.2; dance2_subject4_2835_2925: 100.0/100.0; dance2_subject3_300_450: 94.6/100.0
