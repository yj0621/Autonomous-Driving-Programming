# Frenet-MLP v4

This branch adds a Berlin teacher-data fine-tune and safety-aware longitudinal command shaping for the Frenet-MLP runtime under `experiments/frenet_mlp_20261207/project/team_materials/tln_first_run/experiments/tln_fresh/revision_dynamic_v5`.

## Training data

`training_data_v4/teacher_samples.npz` contains 1,709 aligned feature/label pairs from a Berlin simulation (seed 601512, one obstacle). The sampled-MPCC teacher completed eight conflict-free laps before the 180-second limit. The final recorded lap is held out for validation. The corner interval receives a 1.55 m/s minimum target only when the route corridor is clear; corner samples receive 10x loss weight. On-route obstacle samples use teacher labels and receive an additional 1.8x weight. See `training_data_v4/README.md` and `training_data_v4/training_summary.json` for details.

## Runtime changes

- When the guide is available, apply a curvature-based speed floor and cap, then accept the progress floor only after swept-footprint safety projection.
- Shape deceleration at up to 1.8 m/s² when the projected sequence remains safe. If gradual deceleration is not feasible, retain the safety projection's stronger speed reduction or emergency stop.
- When the guide is unavailable, request a bounded deceleration and pass it through the same feasibility projection.
- Optional training-feature capture is enabled only with `TLN_RECORD_TRAINING_FEATURES=1`.

## Berlin comparison (seed 601512)

One 180-second run per model and obstacle count; all runs recorded zero collisions.

| Obstacles | Model | Completed laps | Best lap (s) | Mean lap (s) |
|---:|---|---:|---:|---:|
| 1 | Original / V2 / V3 / V4 | 9 / 8 / 9 / 8 | 16.719 / 18.550 / 18.261 / 18.620 | 19.541 / 21.318 / 19.061 / 20.241 |
| 3 | Original / V2 / V3 / V4 | 8 / 8 / 8 / 7 | 19.289 / 19.080 / 20.430 / 20.040 | 22.226 / 21.773 / 21.740 / 22.906 |
| 5 | Original / V2 / V3 / V4 | 3 / 7 / 7 / 7 | 23.040 / 18.740 / 21.320 / 22.380 | 24.417 / 23.854 / 23.446 / 23.814 |

V4's measured mean speed in the bottom-corner station interval (10.5–12.5 m) was 2.00 / 1.70 / 1.85 m/s with 1 / 3 / 5 obstacles. A 0.10 m/s sample in the 3-obstacle run was caused by a guide failure after the estimated vehicle footprint already overlapped an obstacle; the safety projector commanded a stop. It was not an MLP low-speed output. V4 had 0 / 1 / 0 hard projection events and 92 / 118 / 304 soft projection events at 1 / 3 / 5 obstacles; V3 had 0 / 0 / 3 hard and 74 / 152 / 398 soft events.

This single-seed comparison does not show a general lap-time improvement over V3. The obstacle-overlap guide failure remains a path/perception issue; safety braking should not be weakened to hide it. The full Korean report is available as `Frenet_MLP_v4_베를린_성능비교_분석.pdf` in the project Drive folder.
