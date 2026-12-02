# Sim2sim acceptance — f1_all_wd_h20ss25_s0_sel10k (MuJoCo CPU, A1–A5 of docs/acceptance_plan.md)

Stance run length for A4: 8 frames @ 50 Hz (= 5 frames @ 30 fps). Overall: **PASS**

| clip | kind | frames | A1 fall | A2 local err mm (limit) | A3 joint err rad (limit) | A4 flat % L/R (limit) | A5 adduct % (limit) | pass |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | trained | 750/750 | no | 8.1 (50) | 0.0287 (0.2) | 98.5/98.4 (90) | 0.00 (3.0) | ✓ |
| dance2_subject1_352_795 | trained | 737/737 | no | 8.0 (50) | 0.0300 (0.2) | 98.4/98.6 (90) | 0.54 (3.0) | ✓ |
| dance2_subject4_2835_2925 | trained | 149/149 | no | 7.6 (50) | 0.0305 (0.2) | 100.0/100.0 (90) | 0.00 (3.0) | ✓ |
| dance2_subject3_300_450 | held-out | 249/249 | no | 37.0 (80) | 0.0526 (0.2) | 96.3/100.0 (90) | 0.00 (3.0) | ✓ |

A4 stance frames per clip (gate 7 sample size, minimum 10): dance1_subject3_255_706: 740/746; dance2_subject1_352_795: 709/723; dance2_subject4_2835_2925: 149/149; dance2_subject3_300_450: 245/249

A4 with the checker's default stance run (5 frames @ 50 Hz, sensitivity only): dance1_subject3_255_706: 98.5/98.4; dance2_subject1_352_795: 98.4/98.6; dance2_subject4_2835_2925: 100.0/100.0; dance2_subject3_300_450: 96.3/100.0
