# Frenet + MLP — 2026-12-07 evaluated checkpoint

This experiment archive is independent of Flow B and branches from the team's
`replace-with-race-stack` baseline. It preserves the matching model, source,
training provenance and saved Berlin evaluation of the frozen five-seed candidate.
It is not a replacement for the team stack or a submission-ready container.

## Model and provenance

- Controller: Frenet grid/DP reference generation, learned motion forecast, action
  decoding and footprint/braking projection. The first steering / speed command
  is applied and the horizon is recomputed at 0.1 s control intervals.
- The actual archived checkpoint has 145 input features, hidden layers 96/64 and
  24 outputs (8 × 3 motion targets decoded into 8 steering/target-speed pairs).
  The 145 inputs are 100 path features, 5 state/command features, 36 LiDAR sectors
  and 4 compensated state features.
- SHA-256 of `frenet_mlp_weights.npz`:
  `4bf7aed332a019c7b9c9eaa64039cb38a0fd20925edd719dd7a57a2095280e9f`.
  It matches the training artifact `expanded.npz` and both evaluation manifests.
- Training seeds: 601401, 601403, 601415, 601417, 601422, 601426, 601462, 601464.
  Validation seed: 601409. The expansion record reports 11,929 original rows
  and 4,986 new training rows (before reflection augmentation).
- Training code and records in [training/](training/) are the historical expansion
  stage, not a standalone retraining recipe: the referenced parent checkpoint,
  earlier-stage scripts and raw trajectory data remain in the original experiment
  store and are not bundled. The trained inference weights are included.

The snapshot includes shared historical teammate modules as dependencies; importing
these files does not assign original authorship to the contributor who archived
them. Existing team files and their histories are unchanged.

## [레이스 스택 사용법] (historical evaluation)

The archived launcher was used in the existing Forza ROS 2 Humble environment
with the standard mount at `/home/misys/shared_dir` and a built race-stack
workspace. The following is the recorded host command pattern, not a new clean
install verification. For a local development replay, set the container and
development seed as appropriate; vary only the obstacle count and seed between
runs, not the controller parameters or checkpoint.

```bash
cd experiments/frenet_mlp_20261207/project
python3 run_team_tln.py --container nice_tu --mode frenet-mlp --map berlin \
  --pose-source sensor --inference-device cpu --headless --auto-start \
  --evaluation 1 --seed 601512
```

Use an isolated existing container/mount; the launcher stages its own files.
This is a Berlin CPU-only MLP archive. Legacy alternate modes in the shared
launcher are not the evaluated MLP; their models/dependencies are not included.
The supplied Gym and race-manager packages must be used unchanged. Package
internals are intentionally not vendored or modified in this archive; the
historical launcher sources the existing ROS workspace. The historical external
timing adapter is preserved for experiment provenance, not certified as part of
an official evaluation setup. Do not use legacy ground-truth pose/debug or reset
options for official driving.

## [변경 사항들] / [내부 조사가 요구되는 파일들]

- `project/team_materials/tln_first_run/experiments/tln_fresh/revision_dynamic_v5/`:
  frozen MLP, weights, feature construction, Frenet planner and collision checks.
- `project/`: historical launcher, sensor localization, configuration, Berlin
  assets, scoring/visualization helpers. Only files under this new experiment
  directory have been added; the team baseline is not overwritten.
- `training/`: checkpoint origin, expansion script and offline metrics.
- `evaluation/`: saved comparison, completion marker and source manifests.

## [자체 평가 결과] — local, held-out Berlin runs

Five seeds (601526, 601531, 601536, 601512, 601521), each with 1/3/5 obstacles,
for 15 MLP and 15 MPCC runs, 180-second limit, zero recorded collisions in both
groups. Some runs stalled; this is not evidence of official private-seed success.

| Obstacles | MLP average consecutive laps | MPCC average consecutive laps | MLP highest lap count | Best lap time in that highest-count run |
| --- | ---: | ---: | ---: | ---: |
| 1 | 7.8 | 7.8 | 9 | 17.90 s |
| 3 | 6.4 | 6.0 | 7 | 20.30 s |
| 5 | 5.6 | 6.4 | 7 | 18.96 s |

MLP 99 total laps versus MPCC 101. See [per-seed results](evaluation/comparison.md)
and [CSV](evaluation/comparison.csv) for the individual run measurements. Original
manifests and tables contain historical artifact paths; those paths are not
available on a fresh Git clone.

No new simulation was run to make this archive. The original evaluation records
are retained; clean installation from `misys:forza_full`, the required
`misys:final_demo` image and full official submission artifacts are not verified
by this branch. The branch must not be represented as submission-ready.
