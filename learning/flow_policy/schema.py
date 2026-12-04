"""Versioned units, action bounds and strict timestamp/label validation."""
import numpy as np

VERSION = 1
HORIZON = 24
DT = .1
LOW = np.array([-.36, 0.], dtype=np.float32)
HIGH = np.array([.36, 3.8], dtype=np.float32)


def normalize(actions):
    return 2 * (np.asarray(actions) - LOW) / (HIGH - LOW) - 1


def denormalize(actions):
    return (np.asarray(actions) + 1) * .5 * (HIGH - LOW) + LOW


def validate(row, max_age_s=.2, max_solve_s=.2):
    """Return rejection reason, or None. Timestamp arithmetic stays integer."""
    t = row.get('teacher')
    if not isinstance(t, dict) or t.get('schema_version') != VERSION:
        return 'missing_teacher_schema'
    if t.get('pose_source') != 'sensor':
        return 'non_sensor_input'
    if not isinstance(t.get('history_reset'), bool):
        return 'missing_reset_flag'
    if not t.get('ok'):
        return 'teacher_infeasible'
    try:
        stamps = [t[k] for k in ('scan_stamp_ns', 'odom_stamp_ns', 'solve_start_ns',
                                 'solve_end_ns', 'command_stamp_ns')]
        if any(not isinstance(x, int) or x <= 0 for x in stamps):
            return 'invalid_timestamp'
        scan, odom, start, end, command = stamps
        if scan != odom or scan != row['sensor_pair_stamp_ns']:
            return 'sensor_misalignment'
        if not scan <= start <= end <= command:
            return 'timestamp_order'
        if (start-scan)*1e-9 > max_age_s:
            return 'stale_observation'
        if (command-start)*1e-9 > max_solve_s:
            return 'late_command'
        if not np.isclose(t['action_dt_s'], DT):
            return 'action_timebase'
        actions = np.asarray(t['actions'], dtype=float)
        if actions.shape != (HORIZON, 2) or not np.isfinite(actions).all():
            return 'invalid_actions'
        if np.any(actions < LOW-1e-6) or np.any(actions > HIGH+1e-6):
            return 'action_bounds'
        command_array = np.asarray(row['command'], dtype=float)
        if command_array.shape != (2,) or not np.isfinite(command_array).all():
            return 'invalid_command'
        if not np.allclose(actions[0], command_array, atol=1e-6, rtol=0):
            return 'command_label_mismatch'
        for array, shape in ((row['state'], (7,)), (row['planned_state'], (7,)),
                             (t['previous_command'], (2,)), (t['route_local'], (16, 2))):
            a = np.asarray(array, dtype=float)
            if a.shape != shape or not np.isfinite(a).all():
                return 'invalid_state_or_route'
        compensation = row.get('compensated_latency_steps', 0)
        if not isinstance(compensation, int) or not 0 <= compensation <= 15:
            return 'invalid_compensation'
        scan_values = np.asarray(row['scan'], dtype=float)
        if scan_values.ndim != 1 or len(scan_values) < 541:
            return 'invalid_scan'
        if not np.any(np.isfinite(scan_values) & (scan_values > .15) & (scan_values <= 30.)):
            return 'no_valid_scan_beams'
    except (KeyError, TypeError, ValueError):
        return 'malformed_record'
    return None
