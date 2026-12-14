# Frenet-MLP V5

## Training

V5 is initialized and trained from scratch using new Berlin Sampled-MPCC
recordings. It uses 4,952 sequences covering 1, 3, and 5 obstacles. The MLP
architecture is 145→128→64→24. No V1–V4 weights, checkpoints, optimizer
states, or normalizers are loaded. `training_data_v5/teacher_samples.npz`
contains the portable training set; rerun `python3 train_frenet_mlp_v5.py`
to reproduce the saved weights.

Clear-path targets around Berlin's bottom corner receive a smooth 1.55 m/s
floor. Obstacle-in-corridor targets retain the teacher's braking labels.

## Runtime changes

- Safety projection lookahead is 4 steps (0.4 s), including when an obstacle
  is tracked. The footprint collision check remains enabled.
- The lateral guide prefers 0.30 m wall clearance with comfort weight 40 to
  reduce wall contact at Berlin's narrow start section.

## Berlin evaluation

With seed 601512 and 180 s per run, V5 completed 9 / 8 / 8 laps for 1 / 3 / 5
obstacles. All three runs had zero collisions. Best laps were 17.94 / 18.53 /
18.18 s. The report and full metrics are in `evaluation_v5.json`.

Obstacle-related speed shaping still starts a median 4.4–5.1 m ahead in these
single runs. An attempt to raise distant obstacle speed labels was discarded:
the car then reached an obstacle and repeatedly stopped under the safety
projection without finding a passable path. Delaying braking further requires
validating the bypass path and clearance first.
