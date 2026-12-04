"""Identical offline/inference features; no GT, obstacle guide or teacher plan."""
from collections import deque
import numpy as np

HISTORY = 4
BEAMS = 541
FEATURE_DIM = 43


class ObservationEncoder:
    def __init__(self, history_mode="strict", perception=False):
        self.perception = perception
        if history_mode not in ("strict", "repeat_initial"):
            raise ValueError("Unsupported history mode")
        self.history_mode = history_mode
        self.frames = deque(maxlen=HISTORY)
        self.last_stamp = None
        self.stamps = deque(maxlen=HISTORY)

    def reset(self):
        self.frames.clear()
        self.stamps.clear()
        self.last_stamp = None

    def push(self, row):
        t = row['teacher']
        stamp = t['scan_stamp_ns']
        if t['history_reset'] or (self.last_stamp is not None and
                not .05 <= (stamp-self.last_stamp)*1e-9 <= .25):
            self.reset()
        dt = .1 if self.last_stamp is None else (stamp-self.last_stamp)*1e-9
        self.last_stamp = stamp
        raw = np.asarray(row['scan'], dtype=np.float32)
        raw = raw[np.linspace(0, len(raw)-1, BEAMS).round().astype(int)]
        valid = np.isfinite(raw) & (raw > .15) & (raw <= 30.)
        distance = np.clip(np.nan_to_num(raw, nan=30., posinf=30., neginf=0.), 0., 30.) / 30.
        self.stamps.append(stamp)
        self.frames.append(np.stack([distance, valid.astype(np.float32)]))
        if len(self.frames) < HISTORY:
            if self.history_mode == 'strict':
                return None
            # Explicit repeated initial observation; equal stamps encode zero elapsed time.
            while len(self.frames) < HISTORY:
                self.frames.appendleft(self.frames[0].copy())
                self.stamps.appendleft(self.stamps[0])
        state = row['state']
        prev = t['previous_command']
        age = (t['solve_start_ns']-stamp)*1e-9
        compensation = row.get('compensated_latency_steps', 0)*.01
        features = np.r_[state[3]/3.8, state[5]/5., state[2]/.36,
                         prev[0]/.36, prev[1]/3.8, age, dt, compensation,
                         np.asarray(t['route_local']).ravel()/9.,
                         np.diff(np.asarray(self.stamps, dtype=np.int64))*1e-9].astype(np.float32)
        if self.perception:
            extra=np.asarray(row['perception_features'],dtype=np.float32)
            if extra.shape!=(56,) or not np.isfinite(extra).all():raise ValueError('Missing/invalid perception context')
            features=np.r_[features,extra].astype(np.float32)
        return np.concatenate(list(self.frames), axis=0), features
