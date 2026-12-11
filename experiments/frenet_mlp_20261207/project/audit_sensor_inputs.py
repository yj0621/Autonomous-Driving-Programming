#!/usr/bin/env python3
"""Record live subscriptions and reject simulator truth in the driving graph."""

import argparse
import json
import time
from pathlib import Path

FORBIDDEN_TOPICS = {
    '/car_state/odom_GT', '/car_state/pose_GT', '/sim/obstacles', '/sim/collision',
    '/sim/obstacles/markers', '/evaluation/tf_GT', '/evaluation/tf_static_GT',
}
DRIVING_NODES = {
    'sensor_localization', 'evaluation_sensor_noise', 'frenet_odom_republisher', 'controller', 'state_machine',
    'spline_planner', 'tracking', 'detect', 'tln_fresh_v5', 'tln_inference', 'ekf_filter_node', 'particle_filter',
}


def forbidden(topic):
    return topic in FORBIDDEN_TOPICS or topic.startswith('/sim/physics_state')


def check_subscriptions(subscriptions):
    return [f'{node} subscribes to {topic}' for node, topics in subscriptions.items()
            for topic in topics if forbidden(topic)]


def main():
    import rclpy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-controller', choices=['ours', 'teammate', 'builtin_tln'], required=True)
    parser.add_argument('--require-registered-scan', action='store_true')
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('sensor_input_auditor')
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.1)
    subscriptions = {}
    node_names = node.get_node_names_and_namespaces()
    for name, namespace in node_names:
        if name in DRIVING_NODES:
            topics = node.get_subscriber_names_and_types_by_node(name, namespace)
            subscriptions[name] = sorted(topic for topic, _ in topics)
    violations = check_subscriptions(subscriptions)
    for name in DRIVING_NODES:
        count = sum(n == name for n, _ in node_names)
        if count > 1:
            violations.append(f'duplicate driving node: {name} ({count})')
    publisher_counts = {}
    if args.expected_controller == 'teammate':
        for topic in ('/drive', '/scan', '/sensor/drive_request', '/localization/odom'):
            publisher_counts[topic] = len(node.get_publishers_info_by_topic(topic))
            if publisher_counts[topic] != 1:
                violations.append(f'{topic} requires one publisher, found {publisher_counts[topic]}')
    expected = ({'sensor_localization', 'controller', 'state_machine', 'spline_planner',
                 'tracking', 'detect', 'frenet_odom_republisher'}
                if args.expected_controller == 'ours' else {'sensor_localization', 'tln_fresh_v5', 'evaluation_sensor_noise'})
    if args.expected_controller == 'builtin_tln':
        expected = {'sensor_localization', 'tln_inference'}
    for missing in expected - subscriptions.keys():
        violations.append(f'required node missing: {missing}')
    expected_topics = ({'controller': '/car_state/odom', 'state_machine': '/car_state/frenet/odom'}
                       if args.expected_controller == 'ours' else {'tln_fresh_v5': '/localization/odom'})
    if args.expected_controller == 'builtin_tln':
        expected_topics = {'tln_inference': '/scan'}
    for name, topic in expected_topics.items():
        if topic not in subscriptions.get(name, []):
            violations.append(f'{name} driving inputs are not initialized: missing {topic}')
    if args.expected_controller == 'teammate':
        for name,topic in (('sensor_localization','/evaluation/noisy_imu'),
                           ('evaluation_sensor_noise','/evaluation/sensor_odom'),
                           ('evaluation_sensor_noise','/vesc/sensors/imu/raw')):
            if topic not in subscriptions.get(name,[]):
                violations.append(f'{name} missing stress-profile input {topic}')
    if args.require_registered_scan:
        topic = '/localization/registered_scan'
        publishers = node.get_publishers_info_by_topic(topic)
        publisher_counts[topic] = len(publishers)
        if len(publishers) != 1 or publishers[0].node_name != 'sensor_localization':
            violations.append('registered scan must come only from sensor localization')
        if topic not in subscriptions.get('tln_fresh_v5', []) or '/scan' in subscriptions.get('tln_fresh_v5', []):
            violations.append('MLP must consume the paired localization scan, not an independent raw scan')
    tf_publishers = sorted({info.node_name for info in node.get_publishers_info_by_topic('/tf')})
    if 'bridge' in tf_publishers:
        violations.append('simulator bridge publishes onto driving /tf')
    report = {'passed': not violations, 'subscriptions': subscriptions,
              'publisher_counts': publisher_counts,
              'driving_tf_publishers': tf_publishers, 'violations': violations,
              'scope': 'live driving nodes; simulator/scorer/tester may use GT for evaluation only'}
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
