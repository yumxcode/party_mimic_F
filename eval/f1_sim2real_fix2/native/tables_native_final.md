
**Native stack (mjlab / MuJoCo-Warp): status (FELL@frame) or joint_err / pitch_rel / end drift**

| condition | A22 | D | T0 | FT2 |
|---|---|---|---|---|
| nominal | je 0.0442, pr +0.33°, drift 8.7 cm | je 0.0483, pr +0.28°, drift 7.7 cm | je 0.0446, pr +0.57°, drift 8.4 cm | je 0.0495, pr +0.26°, drift 6.2 cm |
| pitch −2° | je 0.0445, pr +2.37°, drift 19.2 cm | je 0.0492, pr +2.44°, drift 26.6 cm | je 0.0463, pr +0.76°, drift 4.6 cm | je 0.0527, pr +1.94°, drift 10.1 cm |
| pitch −1° | je 0.0438, pr +1.34°, drift 12.9 cm | je 0.0477, pr +1.34°, drift 15.3 cm | je 0.0450, pr +0.65°, drift 7.7 cm | je 0.0503, pr +1.05°, drift 8.5 cm |
| pitch −0.5° | je 0.0439, pr +0.87°, drift 11.8 cm | je 0.0480, pr +0.79°, drift 10.3 cm | je 0.0448, pr +0.55°, drift 9.7 cm | je 0.0498, pr +0.66°, drift 6.6 cm |
| pitch −0.25° | je 0.0440, pr +0.60°, drift 9.9 cm | je 0.0482, pr +0.55°, drift 9.7 cm | je 0.0449, pr +0.57°, drift 8.1 cm | je 0.0498, pr +0.46°, drift 7.2 cm |
| pitch +0.25° | je 0.0444, pr +0.09°, drift 8.0 cm | je 0.0486, pr +0.05°, drift 5.8 cm | je 0.0445, pr +0.59°, drift 10.4 cm | je 0.0497, pr +0.09°, drift 6.0 cm |
| pitch +0.5° | je 0.0447, pr -0.17°, drift 5.6 cm | je 0.0487, pr -0.18°, drift 4.9 cm | je 0.0445, pr +0.50°, drift 9.5 cm | je 0.0499, pr -0.12°, drift 5.4 cm |
| pitch +1° | je 0.0453, pr -0.66°, drift 3.3 cm | je 0.0495, pr -0.70°, drift 1.0 cm | je 0.0447, pr +0.52°, drift 10.9 cm | je 0.0501, pr -0.48°, drift 3.8 cm |
| pitch +2° | je 0.0470, pr -1.67°, drift 3.4 cm | je 0.0517, pr -1.70°, drift 4.9 cm | je 0.0454, pr +0.36°, drift 11.4 cm | je 0.0513, pr -1.24°, drift 3.3 cm |
| obs noise s0 | je 0.0462, pr +0.10°, drift 10.9 cm | je 0.0498, pr +0.12°, drift 14.1 cm | je 0.0453, pr +0.22°, drift 11.9 cm | je 0.0521, pr +0.12°, drift 17.9 cm |
| obs noise s1 | je 0.0460, pr +0.41°, drift 10.2 cm | je 0.0490, pr +0.38°, drift 7.3 cm | je 0.0462, pr +0.67°, drift 9.4 cm | je 0.0521, pr +0.37°, drift 9.9 cm |
| obs noise s2 | je 0.0450, pr +0.11°, drift 5.0 cm | je 0.0491, pr +0.14°, drift 10.1 cm | je 0.0452, pr +0.54°, drift 11.1 cm | je 0.0524, pr +0.21°, drift 8.4 cm |
| friction 0.4 | je 0.0442, pr +0.35°, drift 9.1 cm | je 0.0483, pr +0.28°, drift 7.2 cm | je 0.0445, pr +0.60°, drift 9.1 cm | je 0.0495, pr +0.25°, drift 6.1 cm |
| friction 0.3 | je 0.0442, pr +0.33°, drift 8.5 cm | je 0.0483, pr +0.29°, drift 7.9 cm | je 0.0445, pr +0.61°, drift 9.6 cm | je 0.0495, pr +0.25°, drift 6.2 cm |
| CoM back 0.56 cm | je 0.0440, pr +0.28°, drift 7.8 cm | je 0.0495, pr +0.21°, drift 6.2 cm | je 0.0441, pr +0.58°, drift 10.7 cm | je 0.0499, pr +0.10°, drift 2.6 cm |
| CoM back 1.5 cm | je 0.0438, pr +0.16°, drift 9.5 cm | je 0.0522, pr -0.12°, drift 4.1 cm | je 0.0444, pr +0.52°, drift 13.0 cm | je 0.0526, pr -0.19°, drift 2.9 cm |
| CoM back 2.6 cm | je 0.0452, pr +0.02°, drift 13.6 cm | je 0.0545, pr -0.55°, drift 9.4 cm | je 0.0449, pr +0.50°, drift 12.2 cm | je 0.0551, pr -0.57°, drift 9.6 cm |
| CoM back 3.2 cm | je 0.0467, pr -0.01°, drift 15.6 cm | je 0.0560, pr -0.79°, drift 10.5 cm | je 0.0460, pr +0.34°, drift 15.6 cm | je 0.0572, pr -0.75°, drift 15.6 cm |

**Native stack (mjlab / MuJoCo-Warp): pitch_rel deg / end drift cm / joint_err of the completed runs**

| condition | A22 | D | T0 | FT2 |
|---|---|---|---|---|
| nominal | +0.33° / 8.7 cm / je 0.0442 | +0.28° / 7.7 cm / je 0.0483 | +0.57° / 8.4 cm / je 0.0446 | +0.26° / 6.2 cm / je 0.0495 |
| pitch −2° | +2.37° / 19.2 cm / je 0.0445 | +2.44° / 26.6 cm / je 0.0492 | +0.76° / 4.6 cm / je 0.0463 | +1.94° / 10.1 cm / je 0.0527 |
| pitch −1° | +1.34° / 12.9 cm / je 0.0438 | +1.34° / 15.3 cm / je 0.0477 | +0.65° / 7.7 cm / je 0.0450 | +1.05° / 8.5 cm / je 0.0503 |
| pitch −0.5° | +0.87° / 11.8 cm / je 0.0439 | +0.79° / 10.3 cm / je 0.0480 | +0.55° / 9.7 cm / je 0.0448 | +0.66° / 6.6 cm / je 0.0498 |
| pitch −0.25° | +0.60° / 9.9 cm / je 0.0440 | +0.55° / 9.7 cm / je 0.0482 | +0.57° / 8.1 cm / je 0.0449 | +0.46° / 7.2 cm / je 0.0498 |
| pitch +0.25° | +0.09° / 8.0 cm / je 0.0444 | +0.05° / 5.8 cm / je 0.0486 | +0.59° / 10.4 cm / je 0.0445 | +0.09° / 6.0 cm / je 0.0497 |
| pitch +0.5° | -0.17° / 5.6 cm / je 0.0447 | -0.18° / 4.9 cm / je 0.0487 | +0.50° / 9.5 cm / je 0.0445 | -0.12° / 5.4 cm / je 0.0499 |
| pitch +1° | -0.66° / 3.3 cm / je 0.0453 | -0.70° / 1.0 cm / je 0.0495 | +0.52° / 10.9 cm / je 0.0447 | -0.48° / 3.8 cm / je 0.0501 |
| pitch +2° | -1.67° / 3.4 cm / je 0.0470 | -1.70° / 4.9 cm / je 0.0517 | +0.36° / 11.4 cm / je 0.0454 | -1.24° / 3.3 cm / je 0.0513 |
| obs noise s0 | +0.10° / 10.9 cm / je 0.0462 | +0.12° / 14.1 cm / je 0.0498 | +0.22° / 11.9 cm / je 0.0453 | +0.12° / 17.9 cm / je 0.0521 |
| obs noise s1 | +0.41° / 10.2 cm / je 0.0460 | +0.38° / 7.3 cm / je 0.0490 | +0.67° / 9.4 cm / je 0.0462 | +0.37° / 9.9 cm / je 0.0521 |
| obs noise s2 | +0.11° / 5.0 cm / je 0.0450 | +0.14° / 10.1 cm / je 0.0491 | +0.54° / 11.1 cm / je 0.0452 | +0.21° / 8.4 cm / je 0.0524 |
| friction 0.4 | +0.35° / 9.1 cm / je 0.0442 | +0.28° / 7.2 cm / je 0.0483 | +0.60° / 9.1 cm / je 0.0445 | +0.25° / 6.1 cm / je 0.0495 |
| friction 0.3 | +0.33° / 8.5 cm / je 0.0442 | +0.29° / 7.9 cm / je 0.0483 | +0.61° / 9.6 cm / je 0.0445 | +0.25° / 6.2 cm / je 0.0495 |
| CoM back 0.56 cm | +0.28° / 7.8 cm / je 0.0440 | +0.21° / 6.2 cm / je 0.0495 | +0.58° / 10.7 cm / je 0.0441 | +0.10° / 2.6 cm / je 0.0499 |
| CoM back 1.5 cm | +0.16° / 9.5 cm / je 0.0438 | -0.12° / 4.1 cm / je 0.0522 | +0.52° / 13.0 cm / je 0.0444 | -0.19° / 2.9 cm / je 0.0526 |
| CoM back 2.6 cm | +0.02° / 13.6 cm / je 0.0452 | -0.55° / 9.4 cm / je 0.0545 | +0.50° / 12.2 cm / je 0.0449 | -0.57° / 9.6 cm / je 0.0551 |
| CoM back 3.2 cm | -0.01° / 15.6 cm / je 0.0467 | -0.79° / 10.5 cm / je 0.0560 | +0.34° / 15.6 cm / je 0.0460 | -0.75° / 15.6 cm / je 0.0572 |
