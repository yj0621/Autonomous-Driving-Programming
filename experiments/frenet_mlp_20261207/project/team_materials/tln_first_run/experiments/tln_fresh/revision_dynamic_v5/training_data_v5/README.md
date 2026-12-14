# Frenet-MLP V5 training data

`teacher_samples.npz` contains 4,952 feature/action sequences newly recorded
from the Berlin Sampled-MPCC teacher, with 1, 3, and 5 obstacles (seeds
602101, 602103, and 602105). Every accepted sample has a 145-value raw input
and an 8-step teacher target. The three teacher sessions completed with zero
collisions.

`train_frenet_mlp_v5.py` initializes a 145→128→64→24 MLP from seeded random
weights, calculates fresh input/output normalization from the training split,
and trains on the recorded labels. It does not load a previous model or
checkpoint. The saved weights and normalizers are therefore a new model.

The bottom-corner teacher occasionally commanded a near stop on a clear path.
For clear-corner targets only, training applies a smooth 1.55 m/s floor;
targets with an obstacle in the route corridor keep the original teacher
braking labels. The runtime safety projection remains active.

An aggressive attempt to delay obstacle speed labels was rejected after the
simulator's hard safety projection stopped at an obstacle without finding a
passable path. The delivered model keeps the teacher's obstacle braking labels.

The 85/15 validation split is a deterministic shuffled sample split. Final
performance is separately checked with a Berlin run using seed 601512 for
each obstacle count.
