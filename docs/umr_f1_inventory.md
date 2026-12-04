# UMR F1 reference set inventory (data/umr_f1, 210 npz)

Raw coverage before any retarget gate; velocities from the root position / yaw of the retargeted qpos at 50 Hz,
in the pelvis heading frame. Bands: stand < 0.15 m/s, slow 0.15-0.8, walk 0.8-1.6, run 1.6-2.4, fast >= 2.4;
lateral |vy| > 0.2 m/s, backward vx < -0.2 m/s, turn |wz| > 0.3 rad/s.

Total: 210 clips, 3263.9 s, 163308 frames at 50 Hz.

| dir | clips | s | stand | slow | walk | run | fast | lateral | backward | turn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100style_locomotion | 4 | 20.0 | 13% | 84% | 3% | 0% | 0% | 71% | 0% | 27% |
| _deferred | 4 | 23.8 | 17% | 47% | 21% | 11% | 5% | 68% | 16% | 60% |
| accad_capability_candidates | 24 | 129.3 | 59% | 21% | 9% | 8% | 2% | 29% | 11% | 28% |
| accad_general | 2 | 15.0 | 99% | 1% | 0% | 0% | 0% | 0% | 0% | 11% |
| accad_running | 12 | 44.7 | 23% | 11% | 21% | 24% | 21% | 36% | 14% | 61% |
| accad_walking | 5 | 29.6 | 15% | 61% | 18% | 6% | 0% | 8% | 19% | 59% |
| accad_walking_extra | 24 | 195.7 | 14% | 55% | 31% | 0% | 0% | 10% | 18% | 57% |
| cmu_capability_candidates | 17 | 66.2 | 66% | 34% | 0% | 0% | 0% | 10% | 2% | 49% |
| cmu_locomotion | 4 | 37.7 | 44% | 51% | 5% | 0% | 0% | 9% | 0% | 39% |
| cmu_slow_top25 | 25 | 217.7 | 20% | 79% | 0% | 0% | 0% | 9% | 18% | 39% |
| from_g1_walk | 29 | 1914.2 | 22% | 67% | 11% | 0% | 0% | 23% | 5% | 57% |
| hdm05_capability_candidates | 8 | 30.4 | 44% | 55% | 1% | 0% | 0% | 40% | 3% | 28% |
| hdm05_locomotion | 6 | 26.9 | 16% | 83% | 1% | 0% | 0% | 47% | 27% | 29% |
| hiphi_getting_up | 1 | 60.7 | 46% | 53% | 1% | 0% | 0% | 16% | 12% | 62% |
| lafan1_dance | 1 | 131.5 | 25% | 71% | 5% | 0% | 0% | 35% | 9% | 76% |
| lafan1_locomotion | 14 | 92.9 | 31% | 61% | 4% | 4% | 2% | 9% | 0% | 43% |
| lafan1_recovery | 2 | 19.9 | 6% | 11% | 52% | 29% | 2% | 48% | 0% | 79% |
| omnicontact_kick | 1 | 64.1 | 20% | 54% | 25% | 0% | 0% | 41% | 23% | 71% |
| s2_l | 13 | 101.9 | 0% | 0% | 14% | 62% | 24% | 42% | 0% | 82% |
| stage2_in | 14 | 41.7 | 5% | 7% | 21% | 53% | 13% | 47% | 8% | 70% |
| **all** | 210 | 3263.9 | 24% | 60% | 11% | 4% | 1% | 23% | 8% | 55% |
