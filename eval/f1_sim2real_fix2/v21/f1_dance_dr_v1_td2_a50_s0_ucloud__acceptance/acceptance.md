# Sim2sim acceptance — f1_dance_dr_v1_td2_a50_s0_ucloud (MuJoCo CPU, A1–A5 of docs/acceptance_plan.md)

Stance run length for A4: 8 frames @ 50 Hz (= 5 frames @ 30 fps). Overall: **FAIL**

| clip | kind | frames | A1 fall | A2 local err mm (limit) | A3 joint err rad (limit) | A4 flat % L/R (limit) | A5 adduct % (limit) | pass |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | trained | 750/750 | no | 10.0 (50) | 0.0443 (0.2) | 98.5/96.0 (90) | 0.00 (3.0) | ✓ |
| dance2_subject1_352_795 | trained | 737/737 | no | 8.9 (50) | 0.0355 (0.2) | 96.6/97.4 (90) | 1.63 (3.0) | ✓ |
| dance2_subject4_2835_2925 | trained | 149/149 | no | 8.5 (50) | 0.0337 (0.2) | 100.0/100.0 (90) | 0.00 (3.0) | ✓ |
| dance2_subject3_300_450 | held-out | 249/249 | no | 45.4 (80) | 0.0815 (0.2) | 86.3/68.8 (90) | 0.00 (3.0) | ✗ |

A4 stance frames per clip (gate 7 sample size, minimum 10): dance1_subject3_255_706: 739/750; dance2_subject1_352_795: 729/733; dance2_subject4_2835_2925: 149/149; dance2_subject3_300_450: 249/231

A4 with the checker's default stance run (5 frames @ 50 Hz, sensitivity only): dance1_subject3_255_706: 98.5/96.0; dance2_subject1_352_795: 96.6/97.4; dance2_subject4_2835_2925: 100.0/100.0; dance2_subject3_300_450: 86.3/68.1
