"""Run the teammate bundle against the installed Forza simulator."""
import os
import json
import subprocess
from pathlib import Path
import yaml
from launch import LaunchDescription
from launch.actions import ExecuteProcess, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    bundle = Path(__file__).resolve().parent
    workspace = Path(os.environ.get('FORZA_WORKSPACE', '/home/misys/forza_ws/race_stack'))
    scripts = bundle / 'experiments/tln_fresh'
    map_name = os.environ.get('TLN_MAP_NAME', 'hangar_1905_v0')
    map_yaml = bundle / 'stack_master/maps' / map_name / f'{map_name}.yaml'
    rviz_file = bundle / 'tln_random_demo.rviz'
    initial_pose_args = []
    if map_name != 'hangar_1905_v0':
        points = json.loads((map_yaml.parent / 'global_waypoints.json').read_text())['global_traj_wpnts_iqp']['wpnts']
        for parameter, field in [('sx', 'x_m'), ('sy', 'y_m'), ('stheta', 'psi_rad')]:
            initial_pose_args.extend(['-p', f'{parameter}:={float(points[0][field])}'])
        view_config = yaml.safe_load(rviz_file.read_text())
        view = view_config['Visualization Manager']['Views']['Current']
        xs, ys = [p['x_m'] for p in points], [p['y_m'] for p in points]
        view['Focal Point'] = {'X': (min(xs) + max(xs)) / 2, 'Y': (min(ys) + max(ys)) / 2, 'Z': 0.0}
        view['Distance'] = 1.7 * max(max(xs) - min(xs), max(ys) - min(ys)) + 5
        rviz_file = Path(os.environ['TLN_LOG_PATH']).parent / f'view_{map_name}.rviz'
        rviz_file.write_text(yaml.safe_dump(view_config, sort_keys=False))
    robot = subprocess.check_output([
        'xacro', str(workspace / 'base_system/f110_simulator/f1tenth_gym_ros/config/ego_racecar.xacro')
    ]).decode()
    live_args = ['--model', 'models_moe96/best_regression.keras',
                 '--mode', os.environ.get('TLN_MODE', 'student')]
    if os.environ.get('TLN_MODE', 'student') in ('teacher', 'frenet-mlp'):
        live_args.append('--latency-compensation')
    sensor_only = os.environ.get('TLN_POSE_SOURCE', 'sensor') == 'sensor'
    for variable, flag in [('TLN_RAW', '--raw'), ('TLN_NO_RESET', '--no-reset'),
                           ('TLN_KEEP_POSE', '--keep-initial-pose')]:
        if os.environ.get(variable) == '1':
            live_args.append(flag)
    if os.environ.get('TLN_ARM_FILE'):
        live_args.extend(['--arm-file', os.environ['TLN_ARM_FILE']])
    bridge = ExecuteProcess(cmd=[
        'python3', str(scripts / 'timed_bridge.py'), '--ros-args', '-r', '__node:=bridge',
        '--params-file', str(bundle / 'sim.yaml'), '-p', f'map_path:={map_yaml}',
        '-p', f'sim_params:={bundle / "sim_params.yaml"}',
        '-p', 'synchronous_control:=true', '-p', 'paced_control:=true', *initial_pose_args], output='screen')
    if sensor_only:
        bridge = ExecuteProcess(cmd=[
            'python3', str(scripts / 'timed_bridge.py'), '--ros-args', '-r', '__node:=bridge',
            '-r', '/tf:=/evaluation/tf_GT', '-r', '/tf_static:=/evaluation/tf_static_GT',
            '--params-file', str(bundle / 'sim.yaml'), '-p', f'map_path:={map_yaml}',
            '-p', f'sim_params:={bundle / "sim_params.yaml"}',
            '-p', 'synchronous_control:=true', '-p', 'paced_control:=true', *initial_pose_args], output='screen')
    obstacles = ExecuteProcess(cmd=['python3', str(scripts / 'tln_random_three.py')], output='screen')
    # Scope CUDA library selection to the user controller; simulator and scorer
    # keep their existing environment. Prefer the host-injected driver over compat.
    import site
    cudnn = Path(site.getusersitepackages()) / 'nvidia/cudnn/lib'
    controller_env = {
        'CUDA_VISIBLE_DEVICES': '0' if os.environ.get('TLN_INFERENCE_DEVICE', 'gpu') == 'gpu' else '-1',
        'LD_LIBRARY_PATH': ':'.join(['/usr/lib/x86_64-linux-gnu', str(cudnn),
                                    os.environ.get('LD_LIBRARY_PATH', '')]),
    }
    controller = ExecuteProcess(cmd=['python3', str(scripts / 'revision_dynamic_v5/live.py'), *live_args],
                                additional_env=controller_env, output='screen')
    if os.environ.get('TLN_MODE') in ('bc', 'flow'):
        controller = ExecuteProcess(cmd=['python3', str(bundle / 'learning/flow_policy/runtime.py'),
                                         '--model', os.environ['BC_MODEL' if os.environ['TLN_MODE']=='bc' else 'FLOW_MODEL'],
                                         '--policy', os.environ['TLN_MODE'], '--device', 'cpu'],
                                    additional_env={'CUDA_VISIBLE_DEVICES': '-1'}, output='screen')
    elif os.environ.get('TLN_MODE') == 'tln24':
        controller = ExecuteProcess(cmd=['python3', str(bundle / 'learning/tln_policy/runtime.py'),
                                         '--model', os.environ['TLN24_MODEL'],
                                         '--device', os.environ.get('TLN_INFERENCE_DEVICE', 'gpu')],
                                    additional_env=controller_env, output='screen')
    evaluation_obstacles = os.environ.get('TLN_EVALUATION_OBSTACLES', '')
    actions = [bridge,
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             parameters=[{'yaml_filename': str(map_yaml), 'use_sim_time': False}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='demo_lifecycle',
             parameters=[{'autostart': True, 'node_names': ['map_server']}]),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot}], remappings=[('/robot_description', '/ego_robot_description')]),
        controller]
    required = [bridge, controller]
    if sensor_only:
        localizer = ExecuteProcess(cmd=[
            'python3', str(bundle / 'sensor_localization.py'), '--map-yaml', str(map_yaml),
            '--waypoints', str(map_yaml.parent / 'global_waypoints.json'),
            '--ready-file', os.environ['TLN_LOCALIZATION_READY']], output='screen')
        actions.append(localizer)
        required.append(localizer)
        noise = ExecuteProcess(cmd=['python3',str(bundle/'evaluation_sensor_noise.py')], output='screen')
        actions.append(noise)
        required.append(noise)
    if evaluation_obstacles:
        result_dir = os.environ['TLN_EVALUATION_RESULT_DIR']
        race_manager = ExecuteProcess(cmd=[
            'ros2', 'launch', 'race_manager', 'race_manager_launch.xml',
            f'map_name:={map_name}', f'seed:={os.environ.get("TLN_SEED", "2026")}',
            f'num_obstacles:={evaluation_obstacles}', f'log_dir:={result_dir}', 'plot:=false'],
            output='screen')
        evaluator = ExecuteProcess(cmd=[
            'python3', os.environ['TLN_EVALUATION_TESTER'],
            '--obstacles', evaluation_obstacles, '--result-dir', result_dir,
            '--ready-file', str(Path(os.environ['TLN_EVALUATION_OUTPUT']).parent / 'evaluation_ready'),
            '--output', os.environ['TLN_EVALUATION_OUTPUT']], output='screen')
        actions.extend([race_manager, evaluator])
        required.extend([race_manager, evaluator])
    else:
        actions.append(obstacles)
        required.append(obstacles)
    if os.environ.get('TLN_HEADLESS') != '1':
        graphics_env = {}
        if os.environ.get('TLN_RVIZ_GPU') == 'nvidia':
            graphics_env = {'__NV_PRIME_RENDER_OFFLOAD': '1', '__GLX_VENDOR_LIBRARY_NAME': 'nvidia'}
        actions.append(Node(package='rviz2', executable='rviz2',
                            prefix=f'python3 {bundle / "rviz_safe.py"} run --fullscreen off --',
                            arguments=['-d', str(rviz_file)],
                            additional_env=graphics_env))
    for process in required:
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=process, on_exit=[EmitEvent(event=Shutdown(reason='Required demo process exited'))])))
    return LaunchDescription(actions)
