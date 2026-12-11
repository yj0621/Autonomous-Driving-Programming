"""Compile the existing CPU prediction kernels before enabling driving."""
import numpy as np
from controller import emergency
from neural_rollout import rollout_actions
from sampled_mpcc import SampledMPCC, reference_safe
from forward_connector import connect


def warmup(world):
    expert = SampledMPCC(world)
    state = np.r_[world.xy(0.), 0., 0., float(world.tangent(0.)), 0., 0.]
    previous = np.zeros(2)
    scan = np.full(1080, 10.)
    # Uses a separate expert instance, so the live controller's history is untouched.
    expert.act(state, scan, [], 0.)
    reference = expert.reference(state, [], 0.)
    origin = np.array(world.mapcfg['origin'][:2])
    obstacles = np.empty((0, 4))
    preview = np.arange(0., 6.01, .1)
    road = np.c_[world.xy(preview), world.tangent(preview)]
    connect(state, road, world.signed, origin, world.mapcfg['resolution'], obstacles)
    reference_safe(reference, reference[:,2].copy(), world.signed, origin,
                   world.mapcfg['resolution'], obstacles)
    rollout_actions(state, previous, 0., reference, np.zeros((6, 2)), expert.params,
                    world.signed, origin, world.mapcfg['resolution'], obstacles,
                    np.zeros((6, 2)))
    emergency(state, previous, expert.params, world.signed, origin,
              world.mapcfg['resolution'], obstacles, 0.)
