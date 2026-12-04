"""Causal sensor/map observation construction; no planner or teacher imports."""
import numpy as np


class RuntimeObservations:
    def __init__(self, world, perception=None):
        self.perception = perception
        self.world = world
        self.previous_state = None
        self.previous_stamp = None
        self.s = None

    def build(self, scan, state, previous_command, stamp, now_ns, solve_estimate):
        dt = .1 if self.previous_stamp is None else float(np.clip((stamp-self.previous_stamp)*1e-9,.05,.25))
        reset = False
        if self.previous_state is not None:
            old = self.previous_state
            heading = old[4]+.5*old[5]*dt
            expected = old[:2]+old[3]*dt*np.array([np.cos(heading),np.sin(heading)])
            yaw_error = (state[4]-old[4]-old[5]*dt+np.pi)%(2*np.pi)-np.pi
            reset = bool(np.linalg.norm(state[:2]-expected)>.25 or abs(yaw_error)>.18)
        self.previous_state = np.asarray(state).copy(); self.previous_stamp = stamp
        if self.perception is None:
            self.s = self.world.project(*state[:2],hint=self.s)
        else:
            self.perception.dt=dt
            self.perception.push(scan,state,previous_command,self.s)
            self.s=self.perception.s
        yaw = state[4]
        rotation = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        route = (self.world.xy(self.s+np.linspace(0.,9.,16))-state[:2])@rotation
        age = max(0.,(now_ns-stamp)*1e-9)
        compensation = int(np.clip(round((age+solve_estimate)/.01),0,15))
        row = {'scan':np.asarray(scan).tolist(),'state':np.asarray(state).tolist(),
                'sensor_pair_stamp_ns':stamp,'compensated_latency_steps':compensation,
                'teacher':{'scan_stamp_ns':stamp,'solve_start_ns':now_ns,
                           'history_reset':reset,'previous_command':np.asarray(previous_command).tolist(),
                           'route_local':route.tolist()}}

        if self.perception is not None:
            from .perception_features import perception_features
            row['perception_features']=perception_features(self.perception,state).tolist()
        return row
