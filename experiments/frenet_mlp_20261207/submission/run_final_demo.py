#!/usr/bin/env python3
"""Container-native, sensor-only Frenet MLP demo using the supplied ROS packages."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import yaml
from instructor_release import ARCHIVE_SHA256, verify_release

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / 'project'
BUNDLE = PROJECT / 'team_materials/tln_first_run'
SCRIPTS = BUNDLE / 'experiments/tln_fresh'
CONTROLLER = SCRIPTS / 'revision_dynamic_v5'
STACK = Path('/home/misys/forza_ws/race_stack')
MAP = BUNDLE / 'stack_master/maps/berlin'
WEIGHTS = CONTROLLER / 'frenet_mlp_weights.npz'
EXPECTED_WEIGHTS = '4bf7aed332a019c7b9c9eaa64039cb38a0fd20925edd719dd7a57a2095280e9f'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--obstacles', type=int, choices=(1, 3, 5), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--output', type=Path, required=True, help='New directory for this run')
    ap.add_argument('--stress', action='store_true',
                    help='Development-only historical fixed noise profile; official noise is external')
    ap.add_argument('--rviz', action='store_true', help='Start visualization (requires X11)')
    args = ap.parse_args()
    if args.seed < 0:
        ap.error('provide a nonnegative seed')
    if digest(WEIGHTS) != EXPECTED_WEIGHTS:
        raise RuntimeError('Frozen model checkpoint does not match expected hash')
    official_archive = HERE/'instructor_settings/final_setting.tar.gz'
    release_hashes = verify_release(official_archive, STACK)
    config = STACK/'stack_master/config/SIM/sim.yaml'
    cfg = yaml.safe_load(config.read_text())
    params = cfg['bridge']['ros__parameters']
    out = args.output.resolve()
    out.mkdir(parents=True)
    (out/'instructor_release_hashes.json').write_text(json.dumps(release_hashes,indent=2)+'\n')
    pose = [float(params[k]) for k in ('sx','sy','stheta')]
    if not all(map(math.isfinite, pose)):
        ap.error('invalid configured public start pose')
    env = os.environ.copy()
    env.update(TLN_MAP_NAME='berlin', TLN_POSE_SOURCE='sensor',
               TLN_INFERENCE_DEVICE='cpu', TLN_SCAN_TOPIC='/localization/registered_scan',
               TLN_LOG_PATH=str(out/'live.jsonl'),
               CUDA_VISIBLE_DEVICES='-1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1', ROS_LOCALHOST_ONLY='1')
    meta = dict(seed=args.seed, num_obstacles=args.obstacles, start_pose=pose,
                pose_source='sensor', development_start=False, instructor_start=True,
                evaluation_fixed_configuration=dict(mode='frenet-mlp', model_sha256=digest(WEIGHTS),
                    simulator='provided GymBridge class + SingleThreadedExecutor',
                    executor_sha256=digest(HERE/'native_single_executor.py'),
                    localizer_sha256=digest(PROJECT/'sensor_localization.py'),
                    localizer_core_sha256=digest(PROJECT/'sensor_localization_core.py'),
                    sim_config_sha256=digest(config), instructor_archive_sha256=ARCHIVE_SHA256,
                    scorer_file_sha256=release_hashes['utilities/nodes/race_manager/race_manager/scorer.py'],
                    scoring='same-session highest lap count then best lap time', session_max_laps=10,
                    session_restart_back_m=3., time_limit_s=180.,
                    map='berlin', action_dt_s=.1, horizon=8, execution_steps=1,
                    inference_device='cpu', latency_compensation=True, stress=args.stress,
                    pose_source='sensor', observation_pairing='reliable_registered_scan', auto_reset=False))
    (out/'run_info.json').write_text(json.dumps(meta, indent=2)+'\n')
    procs = {}
    logs = {}
    def spawn(name, cmd):
        stream=(out/f'{name}.log').open('w')
        logs[name]=stream
        proc=subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                              stderr=subprocess.STDOUT, start_new_session=True)
        procs[name]=proc
        return proc
    def alive(except_names=()):
        dead=[(name,proc.returncode) for name,proc in procs.items()
              if name not in except_names and proc.poll() is not None]
        if dead:
            raise RuntimeError(f'Unexpected child exit: {dead}; see {out}')
    def wait_for(predicate, timeout, description):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            alive()
            if predicate():
                return
            time.sleep(.2)
        raise TimeoutError(f'{description} not ready in {timeout}s; see {out}')
    def event(kind):
        p=out/'live.jsonl'
        if not p.exists():
            return False
        return any(f'"event": "{kind}"' in line for line in p.read_text().splitlines())
    def signal_handler(_sig, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, signal_handler)
    status=1
    try:
        # Use the original installed GymBridge class without subclassing it,
        # replacing callbacks, changing timers or adding GT publications.
        # This external executor choice requires evaluator confirmation.
        spawn('simulator',[sys.executable,str(HERE/'native_single_executor.py'),'--ros-args',
            '-r','__node:=bridge','-r','/tf:=/evaluation/tf_GT','-r','/tf_static:=/evaluation/tf_static_GT',
            '--params-file',str(config),'-p',f'map_path:={MAP/"berlin.yaml"}',
            '-p',f'sim_params:={STACK/"install/stack_master/share/stack_master/config/SIM/sim_params.yaml"}'])
        spawn('localization',[sys.executable,str(PROJECT/'sensor_localization.py'),
            '--map-yaml',str(MAP/'berlin.yaml'),'--initial-pose',*map(str,pose),
            '--ready-file',str(out/'localization_ready'),'--drive-arm-file',str(out/'armed')])
        relay=BUNDLE/'evaluation_sensor_noise.py' if args.stress else HERE/'sensor_relay.py'
        spawn('sensor_relay',[sys.executable,str(relay)])
        spawn('controller',[sys.executable,str(CONTROLLER/'live.py'),'--mode','frenet-mlp',
            '--no-reset','--keep-initial-pose','--latency-compensation','--arm-file',str(out/'armed')])
        wait_for(lambda: event('ready'),180,'MLP and Numba warmup')
        print('MLP ready; waiting for sensor pose',flush=True)
        wait_for(lambda:(out/'localization_ready').exists(),60,'LiDAR/IMU localization')
        if args.rviz:
            spawn('map_server',['ros2','run','nav2_map_server','map_server','--ros-args',
                '-p',f'yaml_filename:={MAP/"berlin.yaml"}'])
            spawn('map_lifecycle',['ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args',
                '-p','autostart:=true','-p',"node_names:=['map_server']"])
            robot = subprocess.check_output(['xacro', str(STACK /
                'base_system/f110_simulator/f1tenth_gym_ros/config/ego_racecar.xacro')],
                env=env, text=True)
            robot_params = out/'robot_description.yaml'
            robot_params.write_text(yaml.safe_dump({'robot_state_publisher': {
                'ros__parameters': {'robot_description': robot}}}, sort_keys=False))
            spawn('robot_state_publisher',['ros2','run','robot_state_publisher','robot_state_publisher',
                '--ros-args','--params-file',str(robot_params),'-r','/robot_description:=/ego_robot_description'])
            view = yaml.safe_load((BUNDLE/'tln_random_demo.rviz').read_text())
            points = json.loads((MAP/'global_waypoints.json').read_text())['global_traj_wpnts_iqp']['wpnts']
            xs = [p['x_m'] for p in points]
            ys = [p['y_m'] for p in points]
            camera = view['Visualization Manager']['Views']['Current']
            camera['Focal Point'] = {'X':(min(xs)+max(xs))/2,'Y':(min(ys)+max(ys))/2,'Z':0.0}
            camera['Distance'] = 1.7*max(max(xs)-min(xs),max(ys)-min(ys))+5
            rviz_file = out/'berlin.rviz'
            rviz_file.write_text(yaml.safe_dump(view,sort_keys=False))
            spawn('rviz',[sys.executable,str(PROJECT/'rviz_safe.py'),'run','--fullscreen','off','--',
                'rviz2','-d',str(rviz_file)])
        race_dir=out/'race_result'
        race_dir.mkdir()
        spawn('race_manager',['ros2','launch','race_manager','race_manager_launch.xml','map_name:=berlin',
            f'seed:={args.seed}',f'num_obstacles:={args.obstacles}',f'log_dir:={race_dir}','plot:=false'])
        monitor=spawn('evaluator',[sys.executable,str(HERE/'session_evaluation_monitor.py'),
            '--seed',str(args.seed),'--obstacles',str(args.obstacles),'--result-dir',str(race_dir),
            '--output',str(out/'evaluation_result.json'),'--ready-file',str(out/'evaluation_ready'),
            '--arm-file',str(out/'armed'),'--start-timeout','90'])
        wait_for(lambda:(out/'evaluation_ready').exists(),60,'race manager obstacle publication')
        wait_for(lambda:any(race_dir.glob('race_result_*.json')),30,'instructor scorer log')
        if args.rviz:
            score_file=sorted(race_dir.glob('race_result_*.json'))[-1]
            spawn('official_report',['ros2','run','race_manager','report',str(score_file),'--watch'])
        audit=spawn('audit',[sys.executable,str(PROJECT/'audit_sensor_inputs.py'),'--expected-controller',
            'teammate','--require-registered-scan','--output',str(out/'sensor_input_audit.json')])
        while audit.poll() is None:
            alive(except_names=('audit',))
            time.sleep(.2)
        if audit.returncode != 0:
            raise RuntimeError('sensor input audit failed')
        (out/'armed').touch()
        print(f'Running frozen MLP, seed={args.seed}, obstacles={args.obstacles}. Log: {out}',flush=True)
        while monitor.poll() is None:
            alive(except_names=('audit','evaluator'))
            time.sleep(.3)
        if monitor.returncode != 0 or not (out/'evaluation_result.json').exists():
            raise RuntimeError('evaluator exited without results')
        result=json.loads((out/'evaluation_result.json').read_text())
        print(json.dumps({k:result[k] for k in ('valid_evaluation','termination_reason','selected_session_id',
            'highest_consecutive_conflict_free_lap_count','best_lap_time_within_highest_count','collisions')},indent=2),flush=True)
        status=0 if result['valid_evaluation'] else 2
    except KeyboardInterrupt:
        print('Interrupted; stopping only this run',file=sys.stderr)
    except Exception as exc:
        print(str(exc),file=sys.stderr)
        (out/'runner_error.txt').write_text(str(exc)+'\n')
    finally:
        (out/'armed').unlink(missing_ok=True)
        for name,proc in reversed(list(procs.items())):
            if proc.poll() is None:
                try: os.killpg(proc.pid,signal.SIGINT)
                except ProcessLookupError: pass
        deadline=time.monotonic()+12
        for name,proc in procs.items():
            if proc.poll() is None:
                try: proc.wait(timeout=max(.1,deadline-time.monotonic()))
                except subprocess.TimeoutExpired:
                    try: os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError: pass
        for stream in logs.values():
            stream.close()
    return status

if __name__ == '__main__':
    sys.exit(main())
