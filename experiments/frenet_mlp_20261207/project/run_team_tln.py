#!/usr/bin/env python3
"""Host launcher for the teammate TLN demo in the existing Forza container."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parent
WORKSPACE = '/home/misys/forza_ws/race_stack'


def tree_sha256(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):
        if (not path.is_file() or '__pycache__' in path.parts or
                path.suffix in ('.pyc', '.nbc', '.nbi', '.keras')):
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def events(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A live writer may not have finished the last line yet.
    return result


def main():
    def handle_termination(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, handle_termination)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container', default='nice_tu')
    parser.add_argument('--mode', choices=['student', 'teacher', 'mpcc-primary', 'bc', 'flow', 'tln24', 'frenet-mlp'], default='student')
    parser.add_argument('--tln24-model', type=Path, help='TLN MPCC24 best.keras beside its config.json')
    parser.add_argument('--flow-model', type=Path, help='Rectified Flow checkpoint; required for mode flow')
    parser.add_argument('--bc-model', type=Path, help='Trained BC best.pt; required for mode bc')
    parser.add_argument('--map', choices=['hangar_1905_v0', 'berlin'], default='hangar_1905_v0')
    parser.add_argument('--raw', action='store_true', help='Disable MPCC correction for student evaluation')
    parser.add_argument('--auto-start', action='store_true', help='Use automatic initial pose and start without Enter')
    parser.add_argument('--auto-reset', action='store_true', help='Allow automatic reset after collisions')
    parser.add_argument('--headless', action='store_true', help='Run without RViz')
    parser.add_argument('--rviz-fullscreen', choices=['on', 'off'], default='on',
                        help='Prepare fullscreen helper before RViz starts (default: on)')
    parser.add_argument('--pose-source', choices=['sensor', 'gt'], default='sensor',
                        help='LiDAR/IMU localization by default; gt is for legacy debugging only')
    parser.add_argument('--rviz-gpu', choices=['nvidia', 'default'], default='nvidia',
                        help='Use NVIDIA PRIME render offload, or the desktop default GPU')
    parser.add_argument('--inference-device', choices=['gpu', 'cpu'], default='gpu',
                        help='TLN inference device; gpu is required by default, with no CPU fallback')
    parser.add_argument('--duration', type=float, default=0, help='Wall seconds after first control; 0 runs until Ctrl+C')
    parser.add_argument('--evaluation', type=int, choices=[1, 3, 5], metavar='{1,3,5}',
                        help='Run the official-format Berlin evaluation with this obstacle count')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--domain-id', type=int, default=86)
    args = parser.parse_args()
    if args.mode == 'tln24':
        if args.tln24_model is None or not args.tln24_model.is_file():
            parser.error('--mode tln24 requires an existing --tln24-model')
        if not (args.tln24_model.parent / 'config.json').is_file():
            parser.error('TLN24 model requires its sibling config.json')
        if args.pose_source != 'sensor' or args.auto_reset or args.raw:
            parser.error('TLN24 requires sensor pose, without reset/raw; it runs a single learned controller')
    if args.mode == 'bc' and (args.bc_model is None or not args.bc_model.is_file()):
        parser.error('--mode bc requires an existing --bc-model')
    if args.mode == 'flow' and (args.flow_model is None or not args.flow_model.is_file()):
        parser.error('--mode flow requires an existing --flow-model')
    if args.mode in ('bc', 'flow') and (args.pose_source != 'sensor' or args.inference_device != 'cpu' or args.auto_reset or args.raw):
        parser.error('BC/Flow requires --pose-source sensor --inference-device cpu, without reset/raw')
    if args.mode == 'frenet-mlp' and (args.pose_source != 'sensor' or args.inference_device != 'cpu' or args.auto_reset or args.raw):
        parser.error('Frenet MLP requires sensor pose and CPU without reset/raw')
    if args.raw and args.mode == 'mpcc-primary':
        parser.error('--raw cannot disable safety validation in mpcc-primary mode')
    map_source = PROJECT / 'maps' / args.map
    if not map_source.is_dir():
        map_source = PROJECT / 'team_materials/tln_first_run/stack_master/maps' / args.map
    for filename in [f'{args.map}.yaml', f'{args.map}.png', 'global_waypoints.json']:
        if not (map_source / filename).is_file():
            parser.error(f'Missing map asset: {map_source / filename}')
    if args.duration < 0 or not math.isfinite(args.duration) or args.seed < 0 or not 0 <= args.domain_id <= 232:
        parser.error('Use a finite nonnegative duration/seed and domain ID 0..232')
    if args.evaluation is not None and args.map != 'berlin':
        parser.error('--evaluation requires --map berlin')
    if args.evaluation is not None and args.duration:
        parser.error('--evaluation controls the 180-second limit; do not use --duration')
    if args.evaluation is not None and args.auto_reset:
        parser.error('--evaluation forbids --auto-reset because a conflict ends the run')
    if args.pose_source == 'sensor' and args.auto_reset:
        parser.error('Sensor-only driving forbids automatic relocation')
    if not args.auto_start and not sys.stdin.isatty():
        parser.error('Use --auto-start for noninteractive runs')
    logs = PROJECT / 'run_logs'
    logs.mkdir(exist_ok=True)
    lock = (logs / '.team_tln.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('Another team TLN demo is running')
    docker = ['docker', 'exec', args.container]
    inspection = json.loads(subprocess.check_output(['docker', 'inspect', args.container]))[0]
    mount = next((m for m in inspection['Mounts'] if m['Destination'] == '/home/misys/shared_dir'), None)
    if mount is None:
        parser.error('The container needs the standard shared_dir mount from dkrun.sh')
    if not inspection['State']['Running']:
        subprocess.run(['docker', 'start', args.container], check=True)
    # A terminated host wrapper can leave its container-side launch alive.
    # The host flock alone cannot detect it; refuse to overwrite its runtime.
    check = """
import json
from pathlib import Path
active = []
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():
        continue
    try:
        argv = (proc / 'cmdline').read_bytes().decode().split('\\0')
    except (OSError, UnicodeDecodeError):
        continue
    if any(arg.endswith(('/revision_dynamic_v5/live.py', '/timed_bridge.py',
                         '/sensor_localization.py', '/tln_random_demo.launch.py', '/learning/flow_policy/runtime.py',
                         '/learning/tln_policy/runtime.py'))
           for arg in argv):
        active.append({'pid': int(proc.name), 'argv': argv})
print(json.dumps(active))
"""
    active = json.loads(subprocess.check_output(docker + ['python3', '-c', check]))
    if active:
        parser.error(f'Container driving processes still active; finish their launch first: {active}')
    display = ''
    xauth = '/run/user/1000/gdm/Xauthority'
    if not args.headless:
        for candidate in dict.fromkeys([os.environ.get('DISPLAY', ''), ':0', ':1']):
            if candidate and subprocess.run(
                ['docker', 'exec', '-e', f'DISPLAY={candidate}', '-e', f'XAUTHORITY={xauth}', args.container,
                 'python3', '-c', 'import tkinter as t; r=t.Tk(); r.withdraw(); r.destroy()'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                display = candidate
                break
        if not display:
            parser.error('No accessible X11 display; use --headless or check Xauthority')
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    name = 'tln_' + stamp
    session = Path(mount['Source']) / 'tln_runs' / name
    session.mkdir(parents=True)
    (logs / name).symlink_to(session, target_is_directory=True)
    shutil.copytree(PROJECT / 'team_materials/tln_first_run', session / 'bundle',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.nbc', '*.nbi', 'results'))
    if args.mode in ('bc', 'flow', 'tln24'):
        shutil.copytree(PROJECT / 'learning', session / 'bundle/learning', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        if args.mode == 'tln24':
            (session / 'bundle/tln24_model').mkdir()
            shutil.copy2(args.tln24_model, session / 'bundle/tln24_model/best.keras')
            shutil.copy2(args.tln24_model.parent / 'config.json', session / 'bundle/tln24_model/config.json')
        else:
            shutil.copy2(args.bc_model if args.mode == 'bc' else args.flow_model, session / f'bundle/{args.mode}_model.pt')
    shutil.copytree(map_source, session / 'bundle/stack_master/maps' / args.map, dirs_exist_ok=True)
    for helper in ('sensor_localization.py', 'sensor_localization_core.py',
                   'rviz_safe.py', 'rviz_fullscreen.py', 'rviz_scan_projection.py'):
        shutil.copy2(PROJECT / helper, session / 'bundle' / helper)
    if (map_source / 'speed_scaling.yaml').exists():
        shutil.copy2(map_source / 'speed_scaling.yaml', session / 'speed_scaling.yaml')
    # Stable source paths let Numba reuse compiled kernels across launches.
    deployment = Path(mount['Source']) / 'tln_runtime'
    shutil.copytree(session / 'bundle', deployment, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.nbc', '*.nbi', 'results'))
    shutil.copy2(PROJECT / 'evaluation_tester.py', deployment / 'evaluation_tester.py')
    shutil.copy2(PROJECT / 'audit_sensor_inputs.py', deployment / 'audit_sensor_inputs.py')
    shutil.copy2(PROJECT / 'rviz_fullscreen.py', deployment / 'rviz_fullscreen.py')
    remote = Path('/home/misys/shared_dir/tln_runs') / name
    model = session / 'bundle/experiments/tln_fresh/revision_dynamic_v5/models_moe96/best_regression.keras'
    if args.mode in ('bc', 'flow'):
        model = session / f'bundle/{args.mode}_model.pt'
    elif args.mode == 'tln24':
        model = session / 'bundle/tln24_model/best.keras'
    elif args.mode == 'frenet-mlp':
        model = session / 'bundle/experiments/tln_fresh/revision_dynamic_v5/frenet_mlp_weights.npz'
    protected = args.mode not in ('teacher', 'bc', 'flow', 'tln24', 'frenet-mlp') and not args.raw
    bundle_hash = tree_sha256(session / 'bundle')
    argument_metadata = dict(vars(args))
    argument_metadata['flow_model'] = str(args.flow_model) if args.flow_model else None
    argument_metadata['bc_model'] = str(args.bc_model) if args.bc_model else None
    argument_metadata['tln24_model'] = str(args.tln24_model) if args.tln24_model else None
    metadata = dict(argument_metadata, protected=protected,
                    display=display, model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                    bundle_sha256=bundle_hash,
                    source_snapshot='bundle', duration_unit='wall_seconds_after_first_control',
                    started_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat())
    metadata['num_obstacles'] = args.evaluation
    metadata['pose_source'] = args.pose_source
    if args.evaluation is not None:
        first = json.loads((map_source / 'global_waypoints.json').read_text())['global_traj_wpnts_iqp']['wpnts'][0]
        metadata['start_pose'] = {'x': first['x_m'], 'y': first['y_m'], 'yaw': first['psi_rad']}
    metadata['evaluation_fixed_configuration'] = {
        'implementation': (f'{args.mode}_only' if args.mode in ('bc', 'flow', 'tln24', 'frenet-mlp') else
                           'teammate_mpcc_only' if args.mode == 'teacher' else
                           'teammate_mpcc_primary_tln_fallback' if args.mode == 'mpcc-primary' else
                           'teammate_tln_only' if args.raw else 'teammate_tln_mpcc'),
        'map': args.map,
        'pose_source': args.pose_source,
        'inference_device': args.inference_device if args.mode != 'teacher' else 'not_used',
        'mode': args.mode, 'raw': args.raw, 'protected': protected,
        'latency_compensation': args.mode in ('teacher', 'frenet-mlp'),
        'test_sensor_noise': {'imu_yaw_rate_sd_rad_s': .025,'imu_accel_sd_m_s2': .10,
                              'odom_xy_sd_m': .012,'odom_yaw_sd_rad': .012,
                              'odom_speed_sd_m_s': .035,'odom_rate_sd_rad_s': .025,
                              'odom_pose_ar1': .85,'imu_rng': 901,'odom_rng': 902},
        'model_sha256': metadata['model_sha256'], 'bundle_sha256': bundle_hash,
    }
    if args.mode in ('bc', 'flow', 'tln24'):
        metadata['evaluation_fixed_configuration'].update(action_dt_s=.1, horizon=24, execution_steps=1, mpcc_enabled=False)
    if args.mode == 'frenet-mlp':
        metadata['evaluation_fixed_configuration'].update(action_dt_s=.1, horizon=8, execution_steps=1, mpcc_enabled=False)
    (session / 'run_info.json').write_text(json.dumps(metadata, indent=2) + '\n')
    env = {'DISPLAY': display, 'XAUTHORITY': xauth, 'ROS_DOMAIN_ID': str(args.domain_id),
           'FORZA_WORKSPACE': WORKSPACE, 'TLN_MODE': args.mode, 'TLN_RAW': str(int(args.raw)),
           'TLN_NO_RESET': str(int(not args.auto_reset)),
           'TLN_KEEP_POSE': str(int(not args.auto_start or args.evaluation is not None)),
           'TLN_HEADLESS': str(int(args.headless)), 'TLN_SEED': str(args.seed),
           'TLN_RVIZ_GPU': args.rviz_gpu,
           'TLN_INFERENCE_DEVICE': args.inference_device,
           'TLN_MAP_NAME': args.map,
           'TLN_POSE_SOURCE': args.pose_source,
           'TLN_LOCALIZATION_READY': str(remote / 'localization_ready'),
           'TLN_EVALUATION_OBSTACLES': '' if args.evaluation is None else str(args.evaluation),
           'TLN_EVALUATION_TESTER': '/home/misys/shared_dir/tln_runtime/evaluation_tester.py',
           'TLN_EVALUATION_RESULT_DIR': str(remote / 'race_result'),
           'TLN_EVALUATION_OUTPUT': str(remote / 'evaluation_result.json'),
           'TLN_LOG_PATH': str(remote / 'live.jsonl'), 'TLN_ARM_FILE': str(remote / 'armed'),
           'TLN_PID_FILE': str(remote / 'launch.pid'),
           'TLN_LAUNCH_FILE': '/home/misys/shared_dir/tln_runtime/tln_random_demo.launch.py',
           'CUDA_VISIBLE_DEVICES': '-1', 'TF_CPP_MIN_LOG_LEVEL': '3', 'PYTHONUNBUFFERED': '1'}
    if args.mode in ('bc', 'flow'):
        env['BC_MODEL' if args.mode == 'bc' else 'FLOW_MODEL'] = f'/home/misys/shared_dir/tln_runtime/{args.mode}_model.pt'
    elif args.mode == 'tln24':
        env['TLN24_MODEL'] = '/home/misys/shared_dir/tln_runtime/tln24_model/best.keras'
    command = ['docker', 'exec']
    for key, value in env.items():
        command.extend(['-e', f'{key}={value}'])
    command += [args.container, 'setsid', '--wait', 'bash', '-lc',
                'source /opt/ros/humble/setup.bash && source "$FORZA_WORKSPACE/install/setup.bash" && '
                'echo $$ > "$TLN_PID_FILE" && exec ros2 launch "$TLN_LAUNCH_FILE"']
    print(f'Logs: {logs / name}', flush=True)
    process = None
    fullscreen_process = None
    fullscreen_log = None
    error = None
    log = (session / 'launch.log').open('w')
    try:
        if not args.headless and args.rviz_fullscreen == 'on':
            fullscreen_log = (session / 'rviz_fullscreen.log').open('w')
            fullscreen_process = subprocess.Popen([
                'docker', 'exec', '-e', f'DISPLAY={display}', '-e', f'XAUTHORITY={xauth}',
                args.container, 'python3', '-u', '/home/misys/shared_dir/tln_runtime/rviz_fullscreen.py',
                '--timeout', '45', '--ready-file', str(remote / 'rviz_fullscreen.ready'),
            ], stdout=fullscreen_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 10
            while not (session / 'rviz_fullscreen.ready').exists():
                if fullscreen_process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('RViz fullscreen helper did not become ready before launch')
                time.sleep(.1)
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        def await_event(kind, timeout=180):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'Launch exited before {kind}')
                if any(e.get('event') == kind for e in events(session / 'live.jsonl')):
                    return
                time.sleep(.5)
            raise RuntimeError(f'Timed out waiting for {kind}')
        await_event('ready')
        if fullscreen_process is not None:
            if fullscreen_process.wait(timeout=40) != 0:
                raise RuntimeError('RViz fullscreen failed; inspect rviz_fullscreen.log')
            print('RViz fullscreen confirmed before driving.', flush=True)
        if args.pose_source == 'sensor':
            deadline = time.monotonic() + 90
            while not (session / 'localization_ready').exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('LiDAR/IMU localization did not converge')
                time.sleep(0.2)
        if args.evaluation is not None:
            deadline = time.monotonic() + 60
            while not (session / 'evaluation_ready').exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError('Official obstacles/evaluation monitor did not become ready')
                time.sleep(0.2)
        print(f'Ready: {args.mode}, MPCC correction={protected}, display={display or "headless"}', flush=True)
        if not args.auto_start:
            input('RViz에서 2D Pose Estimate를 지정한 뒤 Enter를 누르세요: ')
        if args.pose_source == 'sensor':
            subprocess.run([
                'docker', 'exec', '-e', f'ROS_DOMAIN_ID={args.domain_id}', args.container,
                'bash', '-lc', 'source /opt/ros/humble/setup.bash && '
                f'python3 /home/misys/shared_dir/tln_runtime/audit_sensor_inputs.py '
                f'--expected-controller teammate --output {remote}/sensor_input_audit.json'
            ], check=True, stdout=log, stderr=subprocess.STDOUT)
        (session / 'armed').touch()
        await_event('control')
        print('Control started. Ctrl+C to stop.', flush=True)
        start = time.monotonic()
        while not args.duration or time.monotonic() - start < args.duration:
            if process.poll() is not None:
                if args.evaluation is not None and (session / 'evaluation_result.json').exists():
                    break
                raise RuntimeError('Launch exited during the run')
            time.sleep(.5)
    except KeyboardInterrupt:
        print('\nStopping demo...', flush=True)
    except (RuntimeError, EOFError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        error = str(exc)
    finally:
        pid_path = session / 'launch.pid'
        if process is not None and pid_path.exists():
            pid = int(pid_path.read_text().strip())
            # Let ROS launch signal its children once; signaling the whole group
            # here as well interrupts rclpy cleanup with a second SIGINT.
            subprocess.run(docker + ['kill', '-INT', str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                subprocess.run(docker + ['kill', '-TERM', '--', f'-{pid}'], check=False)
                process.wait(timeout=10)
        log.close()
        if fullscreen_process is not None and fullscreen_process.poll() is None:
            fullscreen_process.terminate()
        if fullscreen_log is not None:
            fullscreen_log.close()
        rows = events(session / 'live.jsonl')
        controls = [r for r in rows if r.get('event') == 'control']
        collisions = [r for r in rows if r.get('event') == 'collision']
        summary = {'error': error, 'control_samples': len(controls),
                   'collision_events': len(collisions), 'collision_kinds': [r.get('kind') for r in collisions],
                   'reset_requests': sum(r.get('event') == 'reset_requested' for r in rows),
                   'tln_fallback_calls': sum(r.get('guard', {}).get('tln_called', False) for r in controls),
                   'tln_fallback_selections': sum(r.get('guard', {}).get('tln_selected', False) for r in controls),
                   'mpcc_interventions': sum(r.get('guard', {}).get('intervened', False) for r in controls)}
        if args.pose_source == 'sensor':
            summary['collision_events'] = None
            summary['collision_kinds'] = None
            summary['collision_monitoring'] = 'external evaluator only; not a controller input'
        if controls:
            latencies = sorted(r['latency_ms'] for r in controls)
            wall_seconds = controls[-1]['wall_time'] - controls[0]['wall_time']
            summary.update(physics_seconds=controls[-1]['physics_s'] - controls[0]['physics_s'],
                           wall_seconds=wall_seconds,
                           max_measured_speed_mps=max(r['state'][3] for r in controls),
                           distance_m=sum(math.dist(a['state'][:2], b['state'][:2]) for a, b in zip(controls, controls[1:])),
                           mean_control_latency_ms=sum(r['latency_ms'] for r in controls) / len(controls),
                           max_control_latency_ms=max(r['latency_ms'] for r in controls),
                           median_control_latency_ms=statistics.median(latencies),
                           p95_control_latency_ms=latencies[math.ceil(.95 * len(latencies)) - 1])
            if args.pose_source == 'sensor':
                summary['sensor_elapsed_seconds'] = summary.pop('physics_seconds')
        summary['warmup_seconds'] = next((r['duration_s'] for r in rows if r.get('event') == 'warmup_complete'), None)
        (session / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        evaluation_path = session / 'evaluation_result.json'
        if evaluation_path.exists():
            summary['evaluation_result'] = json.loads(evaluation_path.read_text())
            summary['collision_events'] = summary['evaluation_result'].get('collisions', {}).get('total')
            summary['collision_kinds'] = [e['kind'] for e in summary['evaluation_result'].get('collision_events', [])]
            (session / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2), flush=True)
    if error:
        print('\n'.join((session / 'launch.log').read_text().splitlines()[-35:]), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
