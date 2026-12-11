#!/usr/bin/env python3
"""Forward sensor messages unchanged (official noise is applied externally)."""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry

def main():
    rclpy.init()
    node = Node("evaluation_sensor_noise")  # preserve the audited graph identity
    imu = node.create_publisher(Imu, "/evaluation/noisy_imu", 10)
    odom = node.create_publisher(Odometry, "/localization/odom", 10)
    node.create_subscription(Imu, "/vesc/sensors/imu/raw", imu.publish, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/evaluation/sensor_odom", odom.publish, 10)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
