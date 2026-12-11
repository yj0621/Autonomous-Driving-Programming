"""Invert the unchanged one-period speed actuator model."""
import numpy as np
from numba import njit
from physics import step


@njit(cache=True)
def control_cycle(state, steer, target, previous_steer, params):
    forecast = state.copy()
    for tick in range(10):
        angle = previous_steer if tick < 2 else steer
        forecast = step(forecast, angle, target, params)
    return forecast


@njit(cache=True)
def speed_command(state, previous_steer, steer, next_speed, params):
    low, high = 0., 5.
    for _ in range(16):
        target = (low + high) * .5
        forecast = control_cycle(state, steer, target, previous_steer, params)
        if forecast[3] < next_speed:
            low = target
        else:
            high = target
    return (low + high) * .5


@njit(cache=True)
def decode_forecast(planned, previous_steer, motion, params):
    state = planned.copy()
    if state[3] > .5:
        beta = params[4] * state[5] / state[3] - state[3] * state[5] / (params[0] * 9.81 * params[2])
        state[6] = min(.25,max(-.25,beta))
    else:
        state[6] = 0.
    commands = np.empty((len(motion),2))
    base_speed = state[3]
    for i, (_, delta_speed, learned_steer) in enumerate(motion):
        steer = min(max(learned_steer,max(-.36,previous_steer-.075)),min(.36,previous_steer+.075))
        target = speed_command(state, previous_steer, steer, base_speed+delta_speed, params)
        commands[i] = (steer, target)
        state = control_cycle(state, steer, target, previous_steer, params)
        previous_steer = steer
    return commands
