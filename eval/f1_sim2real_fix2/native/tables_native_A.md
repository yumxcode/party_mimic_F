
**Native stack (mjlab / MuJoCo-Warp): status (FELL@frame) or joint_err / pitch_rel / end drift**

| condition | A22 | R-L2 | T0 |
|---|---|---|---|
| nominal | je 0.0442, pr +0.33°, drift 8.7 cm | je 0.0465, pr +0.28°, drift 3.5 cm | je 0.0446, pr +0.57°, drift 8.4 cm |
| pitch −2° | je 0.0445, pr +2.37°, drift 19.2 cm | je 0.0488, pr +2.51°, drift 9.9 cm | je 0.0463, pr +0.76°, drift 4.6 cm |
| pitch −1° | je 0.0438, pr +1.34°, drift 12.9 cm | je 0.0466, pr +1.33°, drift 7.8 cm | je 0.0450, pr +0.65°, drift 7.7 cm |
| pitch −0.5° | je 0.0439, pr +0.87°, drift 11.8 cm | je 0.0466, pr +0.79°, drift 6.0 cm | je 0.0448, pr +0.55°, drift 9.7 cm |
| pitch −0.25° | je 0.0440, pr +0.60°, drift 9.9 cm | je 0.0465, pr +0.52°, drift 4.3 cm | je 0.0449, pr +0.57°, drift 8.1 cm |
| pitch +0.25° | je 0.0444, pr +0.09°, drift 8.0 cm | je 0.0468, pr +0.02°, drift 2.6 cm | je 0.0445, pr +0.59°, drift 10.4 cm |
| pitch +0.5° | je 0.0447, pr -0.17°, drift 5.6 cm | je 0.0470, pr -0.22°, drift 1.2 cm | je 0.0445, pr +0.50°, drift 9.5 cm |
| pitch +1° | je 0.0453, pr -0.66°, drift 3.3 cm | je 0.0476, pr -0.68°, drift 3.2 cm | je 0.0447, pr +0.52°, drift 10.9 cm |
| pitch +2° | je 0.0470, pr -1.67°, drift 3.4 cm | je 0.0493, pr -1.67°, drift 7.9 cm | je 0.0454, pr +0.36°, drift 11.4 cm |
| obs noise s0 | je 0.0462, pr +0.10°, drift 10.9 cm | je 0.0482, pr +0.19°, drift 7.9 cm | je 0.0453, pr +0.22°, drift 11.9 cm |
| obs noise s1 | je 0.0460, pr +0.41°, drift 10.2 cm | je 0.0476, pr +0.29°, drift 4.4 cm | je 0.0462, pr +0.67°, drift 9.4 cm |
| obs noise s2 | je 0.0450, pr +0.11°, drift 5.0 cm | je 0.0471, pr +0.20°, drift 4.2 cm | je 0.0452, pr +0.54°, drift 11.1 cm |
| friction 0.4 | je 0.0442, pr +0.35°, drift 9.1 cm | je 0.0466, pr +0.29°, drift 2.9 cm | je 0.0445, pr +0.60°, drift 9.1 cm |
| friction 0.3 | je 0.0442, pr +0.33°, drift 8.5 cm | je 0.0466, pr +0.30°, drift 3.6 cm | je 0.0445, pr +0.61°, drift 9.6 cm |
| CoM back 0.56 cm | je 0.0440, pr +0.28°, drift 7.8 cm | je 0.0469, pr +0.18°, drift 3.0 cm | je 0.0441, pr +0.58°, drift 10.7 cm |
| CoM back 1.5 cm | je 0.0438, pr +0.16°, drift 9.5 cm | je 0.0476, pr -0.03°, drift 2.6 cm | je 0.0444, pr +0.52°, drift 13.0 cm |
| CoM back 2.6 cm | je 0.0452, pr +0.02°, drift 13.6 cm | je 0.0490, pr -0.24°, drift 5.8 cm | je 0.0449, pr +0.50°, drift 12.2 cm |
| CoM back 3.2 cm | je 0.0467, pr -0.01°, drift 15.6 cm | je 0.0499, pr -0.35°, drift 8.6 cm | je 0.0460, pr +0.34°, drift 15.6 cm |

**Native stack (mjlab / MuJoCo-Warp): pitch_rel deg / end drift cm / joint_err of the completed runs**

| condition | A22 | R-L2 | T0 |
|---|---|---|---|
| nominal | +0.33° / 8.7 cm / je 0.0442 | +0.28° / 3.5 cm / je 0.0465 | +0.57° / 8.4 cm / je 0.0446 |
| pitch −2° | +2.37° / 19.2 cm / je 0.0445 | +2.51° / 9.9 cm / je 0.0488 | +0.76° / 4.6 cm / je 0.0463 |
| pitch −1° | +1.34° / 12.9 cm / je 0.0438 | +1.33° / 7.8 cm / je 0.0466 | +0.65° / 7.7 cm / je 0.0450 |
| pitch −0.5° | +0.87° / 11.8 cm / je 0.0439 | +0.79° / 6.0 cm / je 0.0466 | +0.55° / 9.7 cm / je 0.0448 |
| pitch −0.25° | +0.60° / 9.9 cm / je 0.0440 | +0.52° / 4.3 cm / je 0.0465 | +0.57° / 8.1 cm / je 0.0449 |
| pitch +0.25° | +0.09° / 8.0 cm / je 0.0444 | +0.02° / 2.6 cm / je 0.0468 | +0.59° / 10.4 cm / je 0.0445 |
| pitch +0.5° | -0.17° / 5.6 cm / je 0.0447 | -0.22° / 1.2 cm / je 0.0470 | +0.50° / 9.5 cm / je 0.0445 |
| pitch +1° | -0.66° / 3.3 cm / je 0.0453 | -0.68° / 3.2 cm / je 0.0476 | +0.52° / 10.9 cm / je 0.0447 |
| pitch +2° | -1.67° / 3.4 cm / je 0.0470 | -1.67° / 7.9 cm / je 0.0493 | +0.36° / 11.4 cm / je 0.0454 |
| obs noise s0 | +0.10° / 10.9 cm / je 0.0462 | +0.19° / 7.9 cm / je 0.0482 | +0.22° / 11.9 cm / je 0.0453 |
| obs noise s1 | +0.41° / 10.2 cm / je 0.0460 | +0.29° / 4.4 cm / je 0.0476 | +0.67° / 9.4 cm / je 0.0462 |
| obs noise s2 | +0.11° / 5.0 cm / je 0.0450 | +0.20° / 4.2 cm / je 0.0471 | +0.54° / 11.1 cm / je 0.0452 |
| friction 0.4 | +0.35° / 9.1 cm / je 0.0442 | +0.29° / 2.9 cm / je 0.0466 | +0.60° / 9.1 cm / je 0.0445 |
| friction 0.3 | +0.33° / 8.5 cm / je 0.0442 | +0.30° / 3.6 cm / je 0.0466 | +0.61° / 9.6 cm / je 0.0445 |
| CoM back 0.56 cm | +0.28° / 7.8 cm / je 0.0440 | +0.18° / 3.0 cm / je 0.0469 | +0.58° / 10.7 cm / je 0.0441 |
| CoM back 1.5 cm | +0.16° / 9.5 cm / je 0.0438 | -0.03° / 2.6 cm / je 0.0476 | +0.52° / 13.0 cm / je 0.0444 |
| CoM back 2.6 cm | +0.02° / 13.6 cm / je 0.0452 | -0.24° / 5.8 cm / je 0.0490 | +0.50° / 12.2 cm / je 0.0449 |
| CoM back 3.2 cm | -0.01° / 15.6 cm / je 0.0467 | -0.35° / 8.6 cm / je 0.0499 | +0.34° / 15.6 cm / je 0.0460 |
