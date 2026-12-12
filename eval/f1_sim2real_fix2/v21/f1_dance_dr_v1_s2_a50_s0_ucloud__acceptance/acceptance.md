# Sim2sim acceptance — f1_dance_dr_v1_s2_a50_s0_ucloud (MuJoCo CPU, A1–A5 of docs/acceptance_plan.md)

Stance run length for A4: 8 frames @ 50 Hz (= 5 frames @ 30 fps). Overall: **FAIL**

| clip | kind | frames | A1 fall | A2 local err mm (limit) | A3 joint err rad (limit) | A4 flat % L/R (limit) | A5 adduct % (limit) | pass |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | trained | 750/750 | no | 9.9 (50) | 0.0343 (0.2) | 98.5/92.7 (90) | 0.00 (3.0) | ✓ |
| dance2_subject1_352_795 | trained | 737/737 | no | 9.3 (50) | 0.0368 (0.2) | 98.7/98.2 (90) | 0.00 (3.0) | ✓ |
| dance2_subject4_2835_2925 | trained | 149/149 | no | 9.1 (50) | 0.0367 (0.2) | 100.0/100.0 (90) | 0.00 (3.0) | ✓ |
| dance2_subject3_300_450 | held-out | 249/249 | no | 42.6 (80) | 0.0834 (0.2) | 53.7/53.9 (90) | 0.00 (3.0) | ✗ |

A4 stance frames per clip (gate 7 sample size, minimum 10): dance1_subject3_255_706: 740/750; dance2_subject1_352_795: 687/707; dance2_subject4_2835_2925: 149/149; dance2_subject3_300_450: 246/241

A4 with the checker's default stance run (5 frames @ 50 Hz, sensitivity only): dance1_subject3_255_706: 98.5/92.7; dance2_subject1_352_795: 98.7/98.2; dance2_subject4_2835_2925: 100.0/100.0; dance2_subject3_300_450: 53.7/53.9
