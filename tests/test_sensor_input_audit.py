from audit_sensor_inputs import check_subscriptions


def test_rejects_indirect_ekf_ground_truth_and_physics_feedback():
    violations = check_subscriptions({
        'ekf_filter_node': ['/car_state/odom_GT'],
        'tln_fresh_v5': ['/sim/physics_state_stamped', '/sim/obstacles'],
    })
    assert len(violations) == 3


def test_allows_only_sensor_and_estimator_inputs():
    assert check_subscriptions({
        'sensor_localization': ['/scan', '/vesc/sensors/imu/raw', '/initialpose'],
        'controller': ['/car_state/odom', '/local_waypoints'],
        'tln_fresh_v5': ['/scan', '/localization/odom', '/initialpose'],
    }) == []
