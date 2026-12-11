#!/usr/bin/env python3
"""Supervise RViz and isolate its shutdown from ROS launch process groups.

Display scans already transformed to the fixed frame to avoid RViz's async
LaserScan TF lock inversion. Forward one normal SIGINT to the owned RViz child.
"""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def prepare_scan_display(command, directory):
    """Copy display config only; never rewrite the user's source .rviz file."""
    import yaml
    command = list(command)
    config_index = None
    for index, token in enumerate(command[:-1]):
        if token in ('-d', '--display-config'):
            config_index = index+1
    if config_index is None:
        return command, []
    original = Path(command[config_index])
    config = yaml.safe_load(original.read_text())
    fixed_frame = config.get('Visualization Manager', {}).get('Global Options', {}).get('Fixed Frame', 'map')
    for index, token in enumerate(command[:-1]):
        if token in ('-f', '--fixed-frame'):
            fixed_frame = command[index+1]
    projections = []

    def visit(value):
        if isinstance(value, dict):
            if value.get('Class') == 'rviz_default_plugins/LaserScan':
                topic = value.get('Topic', {})
                source = topic.get('Value') if isinstance(topic, dict) else topic
                if source:
                    output = f'/rviz_safe_{os.getpid()}/scan_points_{len(projections)}'
                    value['Class'] = 'rviz_default_plugins/PointCloud2'
                    value['Name'] = value.get('Name', 'Scan') + ' (fixed-frame view)'
                    if isinstance(topic, dict):
                        topic['Value'] = output
                    else:
                        value['Topic'] = output
                    projections.append((source, output, fixed_frame))
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(config)
    if projections:
        runtime = Path(directory) / original.name
        runtime.write_text(yaml.safe_dump(config, sort_keys=False))
        command[config_index] = str(runtime)
        print(f'[rviz_safe] Fixed-frame scan display: {original} -> {runtime}; source unchanged', flush=True)
    return command, projections


def close_child(child, timeout=3.0):
    start = time.monotonic()
    requested = False
    while child.poll() is None and time.monotonic() - start < timeout:
        if not requested:
            try:
                child.send_signal(signal.SIGINT)
                requested = True
            except Exception as exc:
                print(f'[rviz_safe] shutdown request failed: {exc}', flush=True)
        time.sleep(.05)
    if child.poll() is not None:
        print(f'[rviz_safe] GUI close completed: pid={child.pid}, code={child.returncode}, '
              f'elapsed={time.monotonic()-start:.3f}s', flush=True)
        return True
    # Explicit failure, not a successful/normal shutdown. Only our child is targeted.
    print(f'[rviz_safe] ERROR: GUI close timed out for pid={child.pid}, requested={requested}; forcing cleanup', flush=True)
    child.terminate()
    try:
        child.wait(timeout=1)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=2)
    return False


def run(command, fullscreen=True, close_timeout=3.0, project_scans=True):
    stop_requested = False

    def stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    child = None
    helper = None
    projectors = []
    try:
        with tempfile.TemporaryDirectory(prefix='rviz_safe_') as directory:
            if project_scans:
                command, projections = prepare_scan_display(command, directory)
                for source, output, frame in projections:
                    projectors.append(subprocess.Popen([
                        sys.executable, '-u', str(Path(__file__).with_name('rviz_scan_projection.py')),
                        '--scan-topic', source, '--output-topic', output, '--fixed-frame', frame,
                    ], start_new_session=True))
            if fullscreen:
                ready = Path(directory) / 'fullscreen.ready'
                helper = subprocess.Popen([
                    sys.executable, '-u', str(Path(__file__).with_name('rviz_fullscreen.py')),
                    '--timeout', '30', '--ready-file', str(ready),
                ], start_new_session=True)
                deadline = time.monotonic() + 5
                while not ready.exists():
                    if stop_requested:
                        return 0
                    if helper.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError('fullscreen helper did not become ready')
                    time.sleep(.05)
            # ROS launch may signal the supervisor's entire process group. Isolating
            # this child is essential; otherwise RViz still receives that SIGINT.
            child = subprocess.Popen(command, start_new_session=True)
            print(f'[rviz_safe] RViz child started: pid={child.pid}', flush=True)
            while child.poll() is None and not stop_requested:
                if helper is not None and helper.poll() not in (None, 0):
                    raise RuntimeError('RViz fullscreen was not confirmed')
                if any(projector.poll() is not None for projector in projectors):
                    raise RuntimeError('RViz-only scan projection exited unexpectedly')
                time.sleep(.05)
            if child.poll() is None and not close_child(child, close_timeout):
                return 1
            code = child.returncode
            print(f'[rviz_safe] RViz exited: code={code}', flush=True)
            return code if code >= 0 else 128 - code
    except Exception as exc:
        print(f'[rviz_safe] ERROR: {exc}', file=sys.stderr, flush=True)
        return 1
    finally:
        if child is not None and child.poll() is None:
            close_child(child, close_timeout)
        if helper is not None and helper.poll() is None:
            helper.terminate()
            try:
                helper.wait(timeout=2)
            except subprocess.TimeoutExpired:
                helper.kill()
                helper.wait()
        for projector in projectors:
            if projector.poll() is None:
                projector.send_signal(signal.SIGINT)
                try:
                    projector.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    projector.kill()
                    projector.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    separator = argv.index('--') if '--' in argv else len(argv)
    options, command = argv[:separator], argv[separator+1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run'])
    parser.add_argument('--fullscreen', choices=['on', 'off'], default='on')
    parser.add_argument('--close-timeout', type=float, default=3.0)
    parser.add_argument('--project-scans', choices=['on', 'off'], default='on')
    args = parser.parse_args(options)
    args.command = command or ['rviz2']
    if args.close_timeout <= 0 or args.close_timeout > 3:
        parser.error('close-timeout must be positive and at most 3 seconds')
    return args


def main():
    args = parse_args()
    return run(args.command, args.fullscreen == 'on', args.close_timeout, args.project_scans == 'on')


if __name__ == '__main__':
    raise SystemExit(main())
