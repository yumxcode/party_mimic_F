# Sim2sim acceptance — f1_all_wd_h20ss25_s0 (MuJoCo CPU, A1–A5 of docs/acceptance_plan.md)

Stance run length for A4: 8 frames @ 50 Hz (= 5 frames @ 30 fps). Overall: **PASS**

| clip | kind | frames | A1 fall | A2 local err mm (limit) | A3 joint err rad (limit) | A4 flat % L/R (limit) | A5 adduct % (limit) | pass |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | trained | 750/750 | no | 8.8 (50) | 0.0375 (0.2) | 95.5/98.8 (90) | 0.00 (3.0) | ✓ |
| dance2_subject1_352_795 | trained | 737/737 | no | 8.7 (50) | 0.0337 (0.2) | 98.4/98.5 (90) | 1.63 (3.0) | ✓ |
| dance2_subject4_2835_2925 | trained | 149/149 | no | 7.8 (50) | 0.0307 (0.2) | 100.0/100.0 (90) | 0.00 (3.0) | ✓ |
| dance2_subject3_300_450 | held-out | 249/249 | no | 37.5 (80) | 0.0537 (0.2) | 98.0/100.0 (90) | 0.00 (3.0) | ✓ |

A4 stance frames per clip (gate 7 sample size, minimum 10): dance1_subject3_255_706: 750/748; dance2_subject1_352_795: 699/722; dance2_subject4_2835_2925: 149/149; dance2_subject3_300_450: 244/249

A4 with the checker's default stance run (5 frames @ 50 Hz, sensitivity only): dance1_subject3_255_706: 95.5/98.8; dance2_subject1_352_795: 98.4/98.5; dance2_subject4_2835_2925: 100.0/100.0; dance2_subject3_300_450: 98.0/100.0
