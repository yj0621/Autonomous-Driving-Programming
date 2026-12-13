# Frenet MLP v4 training data

`teacher_samples.npz` contains 1,709 aligned feature/label pairs recorded from a
Berlin simulation run with seed 601512 and one obstacle. The sampled MPCC
teacher completed eight conflict-free laps before the 180 second limit.

The stored 145-element inputs are the normalized Frenet MLP inputs emitted by
the runtime feature encoder. Labels use the first eight 10 Hz actions from the
measured-input MPCC teacher. The bottom-corner interval at route stations
9.65–13.40 m receives a smooth 1.55 m/s minimum target, except where an
observed obstacle occupies the route corridor within the next 3.2 m. Corner
samples receive a 10x loss weight; samples with an on-route obstacle ahead
receive an additional 1.8x weight. The last recorded lap is held out for
validation.

At runtime, the measured Frenet guide supplies a curvature-based speed
floor and ceiling using a 5.0 m/s² lateral-acceleration budget. The 1.5 m/s
floor is only accepted when the safety projection confirms it. A safety-checked
1.8 m/s² braking slew is used when feasible; the safety projection can
request stronger braking when needed. Acceleration requests remain unchanged.

Recreate the fine-tuned `frenet_mlp_weights.npz` from this machine's raw run
log with `train_frenet_mlp_v4.py`. The raw scan log is intentionally kept out
of the repository; the compact feature/label archive and training summary are
included here for auditability.
