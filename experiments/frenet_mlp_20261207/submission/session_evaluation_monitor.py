#!/usr/bin/env python3
"""Read the instructor scorer's sessions; never alter the race or issue controls."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def choose_best_session(sessions):
    """Rank by highest clean lap count, then the best time in that same session."""
    eligible = [s for s in sessions if int(s.get('lap_count', 0)) > 0
                and s.get('best_lap') is not None]
    return min(eligible, key=lambda s: (-int(s['lap_count']), float(s['best_lap']), int(s['id']))) if eligible else None


def summarize(data, seed, obstacles, reason, valid, run_info=None):
    sessions = data.get('sessions', [])
    selected = choose_best_session(sessions)
    result = {
        'schema_version': 2,
        'official_format': {
            'map': 'berlin', 'obstacle_count': int(obstacles),
            'time_limit_seconds': float(data.get('time_limit_s', 180.0)),
            'session_max_laps': int(data.get('session_max_laps', 10)),
            'session_restart_back_m': float(data.get('session_restart_back_m', 3.0)),
            'stop_on_first_conflict': False,
        },
        'valid_evaluation': bool(valid),
        'termination_reason': reason,
        'seed': seed,
        'selected_session_id': selected['id'] if selected else None,
        'highest_consecutive_conflict_free_lap_count': int(selected['lap_count']) if selected else 0,
        'best_lap_time_within_highest_count': float(selected['best_lap']) if selected else None,
        'sessions': sessions,
        'laps': data.get('laps', []),
        'laps_completed_total': data.get('laps_completed', 0),
        'collisions': data.get('collisions', {}),
        'collision_events': data.get('collision_events', []),
        'teleports': data.get('teleports', []),
        'scorer_finished': data.get('finished'),
        'scorer_finished_at': data.get('finished_at'),
        'scorer_global_best_lap_not_used_for_selection': data.get('best_lap'),
        'source_race_result': data.get('_source'),
    }
    if run_info is not None:
        result['run_inputs'] = {'seed': run_info['seed'], 'start_pose': run_info['start_pose'],
                                'pose_source': run_info['pose_source']}
        fixed = run_info['evaluation_fixed_configuration']
        result['fixed_configuration'] = fixed
        encoded = json.dumps(fixed,sort_keys=True,separators=(',',':')).encode()
        result['configuration_fingerprint'] = hashlib.sha256(encoded).hexdigest()
    return result


def latest(result_dir):
    files = sorted(Path(result_dir).glob('race_result_*.json'))
    if not files:
        return {}
    try:
        data = json.loads(files[-1].read_text())
    except (OSError, ValueError):
        return {}
    data['_source'] = str(files[-1])
    return data


def write_atomic(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from geometry_msgs.msg import PoseArray
    from rclpy.executors import ExternalShutdownException

    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--obstacles',choices=(1,3,5),type=int,required=True)
    ap.add_argument('--result-dir',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--ready-file',type=Path,required=True)
    ap.add_argument('--arm-file',type=Path,required=True)
    ap.add_argument('--start-timeout',type=float,default=90.)
    args=ap.parse_args()

    rclpy.init()
    node=Node('el_session_evaluation_monitor')
    # Read-only evaluation readiness; the monitor is not part of driving.
    def obstacle_ready(msg):
        if len(msg.poses)==args.obstacles:
            args.ready_file.touch()
    sub=node.create_subscription(PoseArray,'/sim/obstacles',obstacle_ready,
        QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    arm_at=None
    started_seen=None
    data={}
    reason='interrupted'
    valid=False
    try:
        node.get_logger().info('armed for instructor session scoring; collisions do not stop the overall run')
        while rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.1)
            now=time.monotonic()
            if args.arm_file.exists() and arm_at is None:
                arm_at=now
            fresh=latest(args.result_dir)
            if fresh:
                data=fresh
            if data.get('timing_started_epoch') is not None and started_seen is None:
                started_seen=now
                node.get_logger().info('start line crossed; instructor scorer clock started')
            if data.get('finished') is not None:
                reason=str(data['finished'])
                valid=reason.startswith('time limit') and started_seen is not None
                node.get_logger().info(f'evaluation finished: {reason}')
                break
            if arm_at is not None and started_seen is None and now-arm_at>=args.start_timeout:
                reason='start_timeout'
                node.get_logger().error('scorer did not start')
                break
            # A watchdog detects a malfunctioning scorer, never awards a score or ends
            # the run early due to collision. The instructor scorer owns the 180 s clock.
            if started_seen is not None and now-started_seen>float(data.get('time_limit_s',180.))+15.:
                reason='scorer_finish_timeout'
                node.get_logger().error('scorer did not report completion')
                break
    except (KeyboardInterrupt,ExternalShutdownException):
        pass
    finally:
        fresh=latest(args.result_dir)
        if fresh: data=fresh
        run_info_path=args.result_dir.parent/'run_info.json'
        info=json.loads(run_info_path.read_text()) if run_info_path.is_file() else None
        result=summarize(data,args.seed,args.obstacles,reason,valid,info)
        write_atomic(args.output,result)
        print(json.dumps({k:result[k] for k in ('termination_reason','valid_evaluation','selected_session_id',
             'highest_consecutive_conflict_free_lap_count','best_lap_time_within_highest_count','collisions')},indent=2),flush=True)
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
    return 0 if valid else 2


if __name__=='__main__':
    raise SystemExit(main())
