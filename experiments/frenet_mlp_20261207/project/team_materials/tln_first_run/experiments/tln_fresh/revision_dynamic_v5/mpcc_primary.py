"""MPCC primary with lazy, collision-checked TLN fallback from sensor inputs."""
import numpy as np

from controller import Controller
from decode import decode
from sampled_mpcc import perceived_geometry
from neural_rollout import rollout_actions


class MPCCPrimaryController(Controller):
    STOP_SPEED = 0.10
    STOP_CYCLES = 5  # Five fresh control samples (nominally 0.5 seconds).

    def __init__(self, world):
        super().__init__(world, protected=True)
        self.stopped_cycles = 0

    def act(self, state, scan, features, predict, obstacles, s):
        previous = self.previous.copy()
        # MPCC must observe the command actually selected on the previous cycle.
        self.mpc.previous = previous.copy()
        proposal, info = self.mpc.act(state, scan, obstacles, s)
        stopped = (abs(state[3]) <= self.STOP_SPEED and
                   proposal[1] <= self.STOP_SPEED)
        self.stopped_cycles = self.stopped_cycles + 1 if stopped else 0
        trigger = ('mpcc_failed' if not info['ok'] else
                   'mpcc_stopped' if self.stopped_cycles >= self.STOP_CYCLES else None)
        detail = {'source': 'mpcc', 'reason': info['status'],
                  'mpcc_ok': info['ok'], 'mpcc_solve_ms': info['solve_ms'],
                  'stopped_cycles': self.stopped_cycles, 'fallback_trigger': trigger,
                  'tln_called': False, 'tln_selected': False}
        prediction = np.empty(0)
        command = np.asarray(proposal, dtype=float).copy()
        trajectory = info['plan']
        if trigger:
            # Run inference only when MPCC fails or persistently commands a stop.
            prediction = np.asarray(predict(), dtype=float)
            detail['tln_called'] = True
            if prediction.shape in ((12,), (39,)) and np.isfinite(prediction).all():
                side = int(np.argmax(prediction[36:39])) if len(prediction) == 39 else None
                selected = prediction[side * 12:side * 12 + 12] if side is not None else prediction
                actions = decode(selected, features)
                measured = state.copy()
                measured[6] = features[84] * .25
                geometry = perceived_geometry(self.w, state, scan, obstacles)
                cost, plan, path = rollout_actions(
                    measured, previous, float(features[85] * 6),
                    np.asarray(info['reference']), np.zeros((6, 2)), self.mpc.params,
                    self.w.signed, np.asarray(self.w.mapcfg['origin'][:2]),
                    self.w.mapcfg['resolution'], geometry, actions)
                detail.update(neural_cost=float(cost), passing_side=side)
                if (np.isfinite(cost) and cost < 1e6 and np.isfinite(plan).all()
                        and np.isfinite(path).all() and plan[0, 1] > self.STOP_SPEED):
                    command = plan[0].copy()
                    trajectory = path.tolist()
                    detail.update(source='tln', reason='checked_neural_fallback', tln_selected=True)
                else:
                    detail['tln_rejected'] = 'unsafe_or_no_forward_command'
            else:
                detail['tln_rejected'] = 'invalid_prediction'
            # Rejection retains MPCC's command, including its full stop on failure.
        self.previous = command.copy()
        self.mpc.previous = command.copy()
        return command, detail, prediction, trajectory
