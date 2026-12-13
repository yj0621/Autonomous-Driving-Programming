"""Fine-tune the Frenet MLP from a fresh Berlin MPCC teacher recording."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


DATA = Path('/tmp/frenet_mlp_review/runs/v4_teacher_seed601512_obs1/live.jsonl')
MODEL = Path(__file__).with_name('frenet_mlp_weights.npz')
ARTIFACTS = Path(__file__).with_name('training_data_v4')
ARTIFACTS.mkdir(parents=True, exist_ok=True)
CORNER_START, CORNER_FULL, CORNER_END, CORNER_RELEASE = 9.65, 10.45, 12.60, 13.40
CORNER_FLOOR_MPS = 1.55


def floor_at(station: float, length: float) -> float:
    s = station % length
    if s < CORNER_START or s >= CORNER_RELEASE:
        return 0.0
    if s < CORNER_FULL:
        z = (s - CORNER_START) / (CORNER_FULL - CORNER_START)
    elif s <= CORNER_END:
        z = 1.0
    else:
        z = (CORNER_RELEASE - s) / (CORNER_RELEASE - CORNER_END)
    z = min(1.0, max(0.0, z))
    return CORNER_FLOOR_MPS * z * z * (3.0 - 2.0 * z)


def lateral_offset(obj, waypoints, xy, yaw):
    point = np.array([float(obj['x']), float(obj['y'])])
    index = int(np.argmin(np.sum((xy - point) ** 2, axis=1)))
    normal = np.array([-np.sin(yaw[index]), np.cos(yaw[index])])
    return float(np.dot(point - xy[index], normal))


def obstacle_blocks_floor(objects, station: float, future_s: float, length: float, waypoints, xy, yaw) -> bool:
    # Keep the corner speed labels only when no observed obstacle lies on the
    # route corridor in the following 3.2 m.
    for obj in objects:
        ds = (float(obj.get('s', station)) - future_s) % length
        d = lateral_offset(obj, waypoints, xy, yaw)
        if 0.0 <= ds <= 3.2 and abs(d) < 0.78:
            return True
    return False


def obstacle_ahead_in_corridor(objects, station: float, length: float, waypoints, xy, yaw) -> bool:
    for obj in objects:
        ds = (float(obj.get('s', station)) - station) % length
        if 0.0 <= ds < 8.0 and abs(lateral_offset(obj, waypoints, xy, yaw)) < 1.0:
            return True
    return False


def forward(params, x):
    h0 = np.maximum(x @ params['0.weight'].T + params['0.bias'], 0.0)
    h1 = np.maximum(h0 @ params['2.weight'].T + params['2.bias'], 0.0)
    z = h1 @ params['4.weight'].T + params['4.bias']
    return z, (x, h0, h1)


def adam_train(params, x, target, weight, train_ids, valid_ids, initial, ystd):
    names = ('0.weight', '0.bias', '2.weight', '2.bias', '4.weight', '4.bias')
    m = {k: np.zeros_like(params[k]) for k in names}
    v = {k: np.zeros_like(params[k]) for k in names}
    best = {k: params[k].copy() for k in names}
    best_loss = float('inf'); best_epoch = 0; step = 0; history = []
    channel_weight = np.tile(np.array([.04, 2.2, 1.0]), 8).astype(np.float32)

    def loss_for(ids):
        pred, _ = forward(params, x[ids])
        err = (pred - target[ids]).reshape(len(ids), 8, 3)
        return float(np.average(np.mean(err**2 * channel_weight.reshape(8, 3), axis=(1, 2)), weights=weight[ids]))

    rng = np.random.default_rng(8041)
    batch_size = min(128, len(train_ids))
    for epoch in range(360):
        order = rng.permutation(train_ids)
        for begin in range(0, len(order), batch_size):
            ids = order[begin:begin + batch_size]
            xb, yb = x[ids], target[ids]
            z, (x0, h0, h1) = forward(params, xb)
            err = (z - yb).reshape(len(ids), 8, 3)
            norm = max(float(np.sum(weight[ids])), 1e-8)
            dz = (2.0 * err * channel_weight.reshape(1, 8, 3)
                  * (weight[ids] / norm)[:, None, None]).reshape(len(ids), 24)
            grads = {}
            grads['4.weight'] = dz.T @ h1 + 2e-5 * (params['4.weight'] - initial['4.weight'])
            grads['4.bias'] = dz.sum(axis=0) + 2e-5 * (params['4.bias'] - initial['4.bias'])
            dh1 = dz @ params['4.weight']
            dz1 = dh1 * (h1 > 0)
            grads['2.weight'] = dz1.T @ h0 + 2e-5 * (params['2.weight'] - initial['2.weight'])
            grads['2.bias'] = dz1.sum(axis=0) + 2e-5 * (params['2.bias'] - initial['2.bias'])
            dh0 = dz1 @ params['2.weight']
            dz0 = dh0 * (h0 > 0)
            grads['0.weight'] = dz0.T @ x0 + 2e-5 * (params['0.weight'] - initial['0.weight'])
            grads['0.bias'] = dz0.sum(axis=0) + 2e-5 * (params['0.bias'] - initial['0.bias'])
            step += 1
            for name in names:
                m[name] = .9 * m[name] + .1 * grads[name]
                v[name] = .999 * v[name] + .001 * grads[name]**2
                mh = m[name] / (1.0 - .9**step)
                vh = v[name] / (1.0 - .999**step)
                params[name] -= 6e-5 * mh / (np.sqrt(vh) + 1e-8)
        train_loss = loss_for(train_ids); valid_loss = loss_for(valid_ids)
        history.append({'epoch': epoch + 1, 'train_loss': train_loss, 'valid_loss': valid_loss})
        if valid_loss < best_loss - 1e-5:
            best_loss = valid_loss; best_epoch = epoch + 1
            best = {k: params[k].copy() for k in names}
        elif epoch + 1 - best_epoch >= 35:
            break
    params.update(best)
    return history, best_epoch, best_loss


def main():
    with np.load(MODEL) as z:
        original = {key: z[key].copy() for key in z.files}
    waypoint_path = Path(__file__).resolve().parents[3] / 'stack_master/maps/berlin/global_waypoints.json'
    wp = json.loads(waypoint_path.read_text())['global_traj_wpnts_iqp']['wpnts']
    waypoint_xy = np.asarray([[p['x_m'], p['y_m']] for p in wp], dtype=np.float64)
    waypoint_yaw = np.asarray([p['psi_rad'] for p in wp], dtype=np.float64)
    length = float(wp[-1]['s_m'])
    x_rows = []; physical_targets = []; stations = []; laps = []; states = []; near_obstacle = []; obstacle_observed = []
    lap = 0; previous_s = None
    with DATA.open() as stream:
        for line in stream:
            try: row = json.loads(line)
            except json.JSONDecodeError: continue
            if row.get('event') != 'control': continue
            teacher = row.get('teacher') or {}
            feature = teacher.get('training_input_normalized')
            actions = teacher.get('actions')
            s = row.get('route_s')
            if (not teacher.get('ok') or teacher.get('status') == 'guide_unavailable'
                    or not feature or not actions or s is None):
                continue
            if previous_s is not None and previous_s > length - 8 and s < 8:
                lap += 1
            previous_s = float(s)
            if len(feature) != 145 or len(actions) < 8: continue
            action = np.asarray(actions[:8], dtype=np.float32)
            state = np.asarray(row['state'], dtype=np.float32)
            objects = row.get('objects') or []
            target = np.zeros((8, 3), dtype=np.float32)
            # Preserve v3 everywhere by default. Supervise only the bottom
            # corner speed profile and states with an obstacle in the route
            # corridor, where the fresh teacher data is relevant.
            x = np.asarray(feature, dtype=np.float32)
            original_z, _ = forward(original, x[None, :])
            original_z = original_z.reshape(8, 3)
            target[:] = original_z
            progress = float(s)
            obstacle_ahead = obstacle_ahead_in_corridor(objects, progress, length, wp, waypoint_xy, waypoint_yaw)
            for k in range(8):
                step_s = (progress + max(float(action[k, 1]), 0.) * .1) % length
                floor = floor_at(step_s, length)
                if obstacle_ahead:
                    target[k, 1] = (action[k, 1] - state[3] - original['y_mean'][k, 1]) / original['y_std'][k, 1]
                    target[k, 2] = (action[k, 0] - original['y_mean'][k, 2]) / original['y_std'][k, 2]
                elif floor and not obstacle_blocks_floor(objects, progress, step_s, length, wp, waypoint_xy, waypoint_yaw):
                    action[k, 1] = max(action[k, 1], floor)
                    target[k, 1] = (action[k, 1] - state[3] - original['y_mean'][k, 1]) / original['y_std'][k, 1]
                progress = step_s
            x_rows.append(x); physical_targets.append(target.ravel()); stations.append(float(s))
            laps.append(lap); states.append(state); near_obstacle.append(obstacle_ahead); obstacle_observed.append(bool(objects))

    x = np.asarray(x_rows, dtype=np.float32)
    target = np.asarray(physical_targets, dtype=np.float32)
    stations = np.asarray(stations); laps = np.asarray(laps); states = np.asarray(states)
    near_obstacle = np.asarray(near_obstacle, dtype=bool)
    obstacle_observed = np.asarray(obstacle_observed, dtype=bool)
    if len(x) < 300: raise RuntimeError(f'not enough teacher samples: {len(x)}')
    holdout_laps = set(sorted(set(laps))[-max(1, len(set(laps)) // 5):])
    valid = np.flatnonzero(np.isin(laps, list(holdout_laps)))
    train = np.flatnonzero(~np.isin(laps, list(holdout_laps)))
    if len(valid) < 50 or len(train) < 200:
        rng = np.random.default_rng(601512); order = rng.permutation(len(x)); cut = int(.82 * len(x))
        train, valid = order[:cut], order[cut:]
    weights = np.ones(len(x), dtype=np.float32)
    corner = (stations >= CORNER_START - .4) & (stations <= CORNER_RELEASE + .4)
    weights[corner] *= 10.0
    weights[near_obstacle] *= 1.8

    # Targets already use the network's normalized output space.
    params = {k: original[k].copy() for k in ('0.weight','0.bias','2.weight','2.bias','4.weight','4.bias')}
    baseline_z, _ = forward(params, x)
    baseline_loss = float(np.average(np.mean((baseline_z[valid] - target[valid])**2, axis=1), weights=weights[valid]))
    history, best_epoch, best_loss = adam_train(params, x, target, weights, train, valid, original, original['y_std'])
    final_z, _ = forward(params, x)
    final_loss = float(np.average(np.mean((final_z[valid] - target[valid])**2, axis=1), weights=weights[valid]))

    out = dict(original); out.update(params)
    np.savez_compressed(MODEL, **out)
    np.savez_compressed(ARTIFACTS / 'teacher_samples.npz',
                        input_normalized=x, targets_normalized=target,
                        station_m=stations, lap_index=laps, state=states,
                        obstacle_ahead=near_obstacle, obstacle_observed=obstacle_observed,
                        sample_weight=weights)
    summary = {
        'source_run': str(DATA), 'seed': 601512, 'map': 'berlin', 'obstacles': 1,
        'sample_count': int(len(x)), 'train_count': int(len(train)), 'validation_count': int(len(valid)),
        'laps_recorded': sorted(int(a) for a in set(laps)), 'held_out_laps': sorted(int(a) for a in holdout_laps),
        'corner_samples_weighted': int(corner.sum()), 'obstacle_ahead_samples': int(near_obstacle.sum()),
        'v3_distillation_samples': int((~corner & ~near_obstacle).sum()),
        'obstacle_observation_samples': int(obstacle_observed.sum()),
        'corner_speed_floor_mps': CORNER_FLOOR_MPS,
        'corner_loss_weight_multiplier': 10.0,
        'corner_floor_station_m': [CORNER_START, CORNER_FULL, CORNER_END, CORNER_RELEASE],
        'validation_normalized_mse_before': baseline_loss,
        'validation_normalized_mse_after': final_loss,
        'best_epoch': int(best_epoch), 'best_weighted_validation_loss': float(best_loss),
        'teacher_run_collisions': 0, 'teacher_run_laps': 8,
        'history': history,
    }
    (ARTIFACTS / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='history'}, indent=2))


if __name__ == '__main__': main()
