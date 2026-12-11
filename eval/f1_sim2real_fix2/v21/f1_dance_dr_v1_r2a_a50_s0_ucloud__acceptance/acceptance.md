# Sim2sim acceptance — f1_dance_dr_v1_r2a_a50_s0_ucloud (MuJoCo CPU, A1–A5 of docs/acceptance_plan.md)

Stance run length for A4: 8 frames @ 50 Hz (= 5 frames @ 30 fps). Overall: **FAIL**

| clip | kind | frames | A1 fall | A2 local err mm (limit) | A3 joint err rad (limit) | A4 flat % L/R (limit) | A5 adduct % (limit) | pass |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | trained | 750/750 | no | 10.6 (50) | 0.0351 (0.2) | 97.7/92.3 (90) | 0.00 (3.0) | ✓ |
| dance2_subject1_352_795 | trained | 737/737 | no | 9.4 (50) | 0.0365 (0.2) | 98.7/96.5 (90) | 0.00 (3.0) | ✓ |
| dance2_subject4_2835_2925 | trained | 149/149 | no | 9.2 (50) | 0.0366 (0.2) | 100.0/100.0 (90) | 0.00 (3.0) | ✓ |
| dance2_subject3_300_450 | held-out | 249/249 | no | 32.8 (80) | 0.0561 (0.2) | 92.4/83.1 (90) | 0.00 (3.0) | ✗ |

A4 stance frames per clip (gate 7 sample size, minimum 10): dance1_subject3_255_706: 742/750; dance2_subject1_352_795: 688/720; dance2_subject4_2835_2925: 149/149; dance2_subject3_300_450: 249/249

A4 with the checker's default stance run (5 frames @ 50 Hz, sensitivity only): dance1_subject3_255_706: 97.7/92.3; dance2_subject1_352_795: 98.7/96.5; dance2_subject4_2835_2925: 100.0/100.0; dance2_subject3_300_450: 92.4/83.1
