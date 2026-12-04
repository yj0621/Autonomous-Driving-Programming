"""Steering increments relative to the actual previous command, shared by training and inference."""
import torch

STEERING_SCALE = .36
DELTA_SCALE = .10


def encode_actions(actions, features):
    previous = features[:, 3:4]
    increments = torch.diff(torch.cat([previous, actions[:, :, 0]], dim=1), dim=1)
    steering = increments * (STEERING_SCALE / DELTA_SCALE)
    if bool((steering.abs() > 1.00001).any()):
        raise ValueError("Teacher steering increment exceeds declared action representation")
    return torch.stack([steering, actions[:, :, 1]], dim=-1)


def decode_actions(actions, features):
    bounded = actions.clamp(-1, 1)
    previous = features[:, 3] * STEERING_SCALE
    steering = []
    for index in range(actions.shape[1]):
        previous = (previous + DELTA_SCALE * bounded[:, index, 0]).clamp(-STEERING_SCALE, STEERING_SCALE)
        steering.append(previous / STEERING_SCALE)
    return torch.stack([torch.stack(steering, dim=1), bounded[:, :, 1]], dim=-1)
