"""Allow a ready vehicle to execute its own learned launch command."""
import numpy as np


def resume_prefix(state, previous, proposal, predicted):
    if abs(state[3]) >= .12 or proposal[1] > .08 or previous[1] > .08:
        return proposal, predicted, 0
    positive = np.flatnonzero(predicted[1:,1] > .08)
    if not len(positive):
        return proposal, predicted, 0
    index = int(positive[0])+1
    # Only remove a stationary preparation prefix. Do not skip ahead over
    # a forward maneuver, and retain the actuator's steering slew.
    if np.any(predicted[:index,1] > .08):
        return proposal, predicted, 0
    # The network can request a steering angle outside the actuator range.
    # Compare the measured angle with the reachable target before waiting
    # for steering preparation, using the same limits as command projection.
    steer = float(np.clip(predicted[index,0], -.36, .36))
    if abs(steer-state[2]) > .09:
        # Aim the wheels toward the predicted launch while remaining stopped.
        steer = np.clip(steer,max(-.36,previous[0]-.075),min(.36,previous[0]+.075))
        plan = np.repeat([[steer,0.]], len(predicted), axis=0)
        return plan[0].copy(),plan,-index
    tail = predicted[index:].copy()
    plan = np.concatenate((tail,np.repeat(tail[-1:],index,axis=0)))
    decoded = np.array([np.clip(steer,max(-.36,previous[0]-.075),min(.36,previous[0]+.075)),
                        np.clip(plan[0,1],0.,5.)])
    return decoded,plan,index
