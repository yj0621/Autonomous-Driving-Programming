# Frenet-MLP v4

This branch adds a Berlin teacher-data fine-tune and safety-aware longitudinal command shaping for the Frenet-MLP runtime under `experiments/frenet_mlp_20261207/project/team_materials/tln_first_run/experiments/tln_fresh/revision_dynamic_v5`.

## Training data

`training_data_v4/teacher_samples.npz` contains 1,709 aligned feature/label pairs from a Berlin simulation (seed 601512, one obstacle). The sampled-MPCC teacher completed eight conflict-free laps before the 180-second limit. The final recorded lap is held out for validation. The corner interval receives a 1.55 m/s minimum target only when the route corridor is clear; corner samples receive 10x loss weight. On-route obstacle samples use teacher labels and receive an additional 1.8x weight. See `training_data_v4/README.md` and `training_data_v4/training_summary.json` for details.

## Runtime changes

- When the guide is available, apply a curvature-based speed floor and cap, then accept the progress floor only after swept-footprint safety projection. The lateral DP obstacle comfort cost is 20 (up from 4), favoring paths with the configured 0.15 m footprint clearance.
- Shape deceleration at up to 1.8 m/s² when the projected sequence remains safe. If gradual deceleration is not feasible, retain the safety projection's stronger speed reduction or emergency stop.
- When the guide is unavailable, request a bounded deceleration and pass it through the same feasibility projection.
- Optional training-feature capture is enabled only with `TLN_RECORD_TRAINING_FEATURES=1`.

## Berlin comparison (seed 601512)

One 180-second run per model and obstacle count; all runs recorded zero collisions.

| Obstacles | Model | Completed laps | Best lap (s) | Mean lap (s) |
|---:|---|---:|---:|---:|
| 1 | Original / V2 / V3 / V4 | 9 / 8 / 9 / 9 | 16.719 / 18.550 / 18.261 / 19.210 | 19.541 / 21.318 / 19.061 / 20.073 |
| 3 | Original / V2 / V3 / V4 | 8 / 8 / 8 / 7 | 19.289 / 19.080 / 20.430 / 20.380 | 22.226 / 21.773 / 21.740 / 22.936 |
| 5 | Original / V2 / V3 / V4 | 3 / 7 / 7 / 7 | 23.040 / 18.740 / 21.320 / 21.010 | 24.417 / 23.854 / 23.446 / 23.312 |

V4's measured mean / p10 / minimum speed in the bottom-corner station interval (10.5–12.5 m) was 2.10/1.44/1.24, 1.61/1.43/1.37, and 1.75/1.45/1.39 m/s with 1/3/5 obstacles. Corner peak measured deceleration fell from V3's 5.03/3.05/7.31 to V4's 1.79/2.41/2.82 m/s². V4 had 0/0/0 hard and 46/127/288 soft projection events at 1/3/5 obstacles; V3 had 0/0/3 hard and 74/152/398 soft events. A single guide-unavailable fallback occurred at station 31 m in the 3-obstacle run; its target remained 1.38 m/s, and no stop or collision occurred.

This single-seed comparison shows lower corner deceleration and no hard projection, while lap-time changes remain mixed (3-obstacle mean is slower than V3; 5-obstacle mean is slightly faster). The guide-unavailable fallback remains a path/perception issue; safety braking should not be weakened to hide it. The full Korean report is available as `Frenet_MLP_v4_베를린_성능비교_분석.pdf` in the project Drive folder.
