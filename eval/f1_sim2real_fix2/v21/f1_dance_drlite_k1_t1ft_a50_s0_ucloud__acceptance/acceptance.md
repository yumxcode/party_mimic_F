# Sim2sim acceptance — f1_dance_drlite_k1_t1ft_a50_s0_ucloud (MuJoCo CPU, A1–A5 of docs/acceptance_plan.md)

Stance run length for A4: 8 frames @ 50 Hz (= 5 frames @ 30 fps). Overall: **PASS**

| clip | kind | frames | A1 fall | A2 local err mm (limit) | A3 joint err rad (limit) | A4 flat % L/R (limit) | A5 adduct % (limit) | pass |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | trained | 750/750 | no | 9.8 (50) | 0.0345 (0.2) | 98.7/97.2 (90) | 0.00 (3.0) | ✓ |
| dance2_subject1_352_795 | trained | 737/737 | no | 9.4 (50) | 0.0365 (0.2) | 97.9/98.2 (90) | 0.27 (3.0) | ✓ |
| dance2_subject4_2835_2925 | trained | 149/149 | no | 9.9 (50) | 0.0361 (0.2) | 100.0/100.0 (90) | 0.00 (3.0) | ✓ |
| dance2_subject3_300_450 | held-out | 249/249 | no | 32.8 (80) | 0.0499 (0.2) | 97.6/100.0 (90) | 0.00 (3.0) | ✓ |

A4 stance frames per clip (gate 7 sample size, minimum 10): dance1_subject3_255_706: 750/749; dance2_subject1_352_795: 715/726; dance2_subject4_2835_2925: 149/149; dance2_subject3_300_450: 249/249

A4 with the checker's default stance run (5 frames @ 50 Hz, sensitivity only): dance1_subject3_255_706: 98.7/97.2; dance2_subject1_352_795: 97.9/98.2; dance2_subject4_2835_2925: 100.0/100.0; dance2_subject3_300_450: 97.6/100.0
