#!/usr/bin/env python3
"""Run sequential Berlin comparisons with optional RViz display."""

import argparse
import json
from datetime import datetime
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from evaluation_report import compare_implementations
from evaluation_tester import write_summary

PROJECT = Path(__file__).resolve().parent
WORKSPACE = '/home/misys/forza_ws/race_stack'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container', default='nice_tu')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--algorithm', choices=['PP', 'MAP'], default='PP')
    parser.add_argument('--speed-scale', type=float, default=0.5)
    parser.add_argument('--pose-source', choices=['sensor', 'gt'], default='sensor')
    parser.add_argument('--variants', nargs='+', choices=['ours', 'tln_mpcc', 'tln_only', 'mpcc_only'],
                        default=['ours', 'tln_mpcc', 'tln_only', 'mpcc_only'])
    parser.add_argument('--gui', action='store_true', help='show RViz during each run')
    parser.add_argument('--rviz-gpu', choices=['default', 'nvidia'], default='default')
    parser.add_argument('--inference-device', choices=['gpu', 'cpu'], default='gpu')
    parser.add_argument('--output')
    parser.add_argument('--resume', action='store_true', help='resume an existing suite output directory')
    args = parser.parse_args()
    if args.seed < 0 or not 0 < args.speed_scale <= 1:
        parser.error('seed must be nonnegative and speed-scale must be in (0, 1]')
    inspection = json.loads(subprocess.check_output(['docker', 'inspect', args.container]))[0]
    mount = next(m for m in inspection['Mounts'] if m['Destination'] == '/home/misys/shared_dir')
    shared = Path(mount['Source'])
    if not inspection['State']['Running']:
        subprocess.run(['docker', 'start', args.container], check=True)
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S')
    output = Path(args.output) if args.output else PROJECT / 'run_logs' / f'evaluation_suite_{stamp}'
    output.mkdir(parents=True, exist_ok=args.resume)
    records = []
    runs = []
    completed = set()
    if args.resume and (output / 'manifest.json').exists():
        previous = json.loads((output / 'manifest.json').read_text())
        for record in previous:
            result_path = Path(record['result']) if record.get('result') else None
            if record.get('exit_code') != 0 or result_path is None or not result_path.exists():
                continue
            run = json.loads(result_path.read_text())
            if run.get('run_inputs', {}).get('pose_source') != args.pose_source:
                parser.error('Cannot resume a suite with a different pose source; choose a new output directory')
            if not run.get('valid_evaluation', False):
                continue
            run['_result_file'] = str(result_path)
            records.append(record)
            runs.append(run)
            completed.add((record['variant'], record['obstacles']))
    available = {'ours': (f'ours_{args.algorithm}', None),
                 'tln_mpcc': ('teammate_tln_mpcc', []),
                 'tln_only': ('teammate_tln_only', ['--raw']),
                 'mpcc_only': ('teammate_mpcc_only', ['--mode', 'teacher'])}
    variants = [available[key] for key in dict.fromkeys(args.variants)]
    print(f'SUITE {output}', flush=True)
    for label, flags in variants:
        for count in (1, 3, 5):
            if (label, count) in completed:
                print(f'SKIP completed {label} obstacles={count}', flush=True)
                continue
            root = shared / ('forza_bags' if flags is None else 'tln_runs')
            before = set(root.glob('*/evaluation_result.json'))
            if flags is None:
                command = ['docker', 'exec', '-e', 'ROS_DOMAIN_ID=86', args.container,
                           'bash', f'{WORKSPACE}/run_forza.sh', args.algorithm, 'berlin',
                           str(args.seed), str(count), str(args.speed_scale),
                           '--evaluation', 'on', '--auto-start']
                command += ['--pose-source', args.pose_source]
            else:
                command = ['python3', str(PROJECT / 'run_team_tln.py'), '--container', args.container,
                           '--map', 'berlin', '--seed', str(args.seed), '--evaluation', str(count),
                           '--auto-start', '--rviz-gpu', args.rviz_gpu, *flags]
                command += ['--pose-source', args.pose_source]
                command += ['--inference-device', args.inference_device]
            if not args.gui:
                command.append('--headless')
            elif flags is None:
                command += ['--rviz-fullscreen', 'on']
            else:
                command += ['--rviz-fullscreen', 'on']
            print(f'START {label} obstacles={count}', flush=True)
            log_path = output / f'{label}_obs{count}.log'
            started = time.monotonic()
            with log_path.open('w') as log:
                result = subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
            fresh = sorted(set(root.glob('*/evaluation_result.json')) - before)
            record = {'variant': label, 'obstacles': count, 'command': command,
                      'exit_code': result.returncode, 'wall_seconds': time.monotonic() - started,
                      'log': str(log_path), 'result': str(fresh[-1]) if len(fresh) == 1 else None}
            if len(fresh) == 1:
                run = json.loads(fresh[0].read_text())
                run['_result_file'] = str(fresh[0])
                runs.append(run)
                record.update(laps=run['highest_consecutive_conflict_free_lap_count'],
                              best_lap=run['best_lap_time_within_highest_count'],
                              reason=run['termination_reason'])
            records.append(record)
            write_summary(output / 'manifest.json', records)
            write_summary(output / 'comparison.json', compare_implementations(runs))
            print(f'FINISH {label} obstacles={count} {json.dumps(record)}', flush=True)
            if (result.returncode != 0 or len(fresh) != 1 or
                    not runs[-1].get('valid_evaluation', False)):
                raise SystemExit(f'Run infrastructure failed; inspect {log_path}')
    print(f'COMPLETE {output / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
