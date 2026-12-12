#!/usr/bin/env python3
"""Common LiDAR + IMU localizer for PP and teammate controllers.

Inputs: /scan, /vesc/sensors/imu/raw, operator /initialpose only.
Absolute IMU orientation, simulator odometry, collision flags, physics state,
obstacle geometry and simulator TF are deliberately never consumed.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from ackermann_msgs.msg import AckermannDriveStamped

from sensor_localization_core import LikelihoodField, wrap_angle


class SensorLocalization(Node):
    def __init__(self, args):
        super().__init__('sensor_localization')
        self.args = args
        config = yaml.safe_load(Path(args.map_yaml).read_text())
        pixels = np.asarray(Image.open(Path(args.map_yaml).parent / config['image']).convert('L'))
        # YAML occupancy convention, including negate; unknown pixels are not free.
        occupancy = pixels / 255.0 if config.get('negate', 0) else 1 - pixels / 255.0
        self.field = LikelihoodField(occupancy < config.get('free_thresh', 0.196),
                                     config['resolution'], config['origin'])
        self.pose = None
        if args.initial_pose is not None:
            self.pose = np.asarray(args.initial_pose, dtype=float)
        elif args.waypoints:
            first = json.loads(Path(args.waypoints).read_text())['global_traj_wpnts_iqp']['wpnts'][0]
            self.pose = np.array([first['x_m'], first['y_m'], first['psi_rad']], dtype=float)
        self.velocity = 0.0
        self.rate = 0.0
        self.acceleration = 0.0
        self.imu_time = None
        self.previous_stamp = None
        self.last_publish = None
        self.last_fit_stamp = None
        self.tracking_frames = 0
        self.last_valid_wall_time = None
        self.latest_drive = None
        self.drive_received_at = None
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.create_subscription(AckermannDriveStamped, '/sensor/drive_request', self.on_drive, 10)
        self.create_timer(0.02, self.drive_guard)
        self.odom_pub = self.create_publisher(Odometry, '/evaluation/sensor_odom', 10)
        # Publish the exact scan used for accepted pose estimation. The controller
        # can pair the two reliable messages by their unchanged sensor stamp.
        self.registered_scan_pub = self.create_publisher(LaserScan, '/localization/registered_scan', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/localization/pose', 10)
        self.status_pub = self.create_publisher(String, '/localization/status', 10)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Imu, '/evaluation/noisy_imu', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_initialpose, 10)
        self.get_logger().info('sensor-only inputs: LiDAR + IMU; waiting for scan registration')

    def on_drive(self, message):
        self.latest_drive = message
        self.drive_received_at = time.monotonic()

    def drive_guard(self):
        now = time.monotonic()
        fresh = (self.last_valid_wall_time is not None and now-self.last_valid_wall_time < .25
                 and self.drive_received_at is not None and now-self.drive_received_at < .3)
        if self.args.drive_arm_file and not Path(self.args.drive_arm_file).exists():
            fresh = False
        message = self.latest_drive if fresh else AckermannDriveStamped()
        self.drive_pub.publish(message)

    def on_imu(self, message):
        rate = float(message.angular_velocity.z)
        accel = float(message.linear_acceleration.x)
        if math.isfinite(rate) and math.isfinite(accel):
            self.rate = rate
            self.acceleration = float(np.clip(accel, -12, 12))
            self.imu_time = time.monotonic()

    def on_initialpose(self, message):
        p, q = message.pose.pose.position, message.pose.pose.orientation
        pose = np.array([p.x, p.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))])
        if not np.isfinite(pose).all():
            return
        self.pose = pose
        self.velocity = 0.0
        self.previous_stamp = None
        self.last_fit_stamp = None
        self.tracking_frames = 0
        self.last_valid_wall_time = None
        if self.args.ready_file:
            Path(self.args.ready_file).unlink(missing_ok=True)

    def on_scan(self, message):
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        if self.pose is None or self.imu_time is None or time.monotonic() - self.imu_time > 0.3:
            return
        if self.last_publish is not None and stamp - self.last_publish < 0.045:
            return
        dt = 0.0 if self.previous_stamp is None else stamp - self.previous_stamp
        if dt < 0 or dt > 0.3:
            self.previous_stamp = stamp
            self.velocity = 0.0
            self.tracking_frames = 0
            return
        previous = self.pose.copy()
        predicted_speed = float(np.clip(self.velocity + self.acceleration * dt, -1, 10))
        prediction = previous.copy()
        heading = previous[2] + 0.5 * self.rate * dt
        prediction[:2] += predicted_speed * dt * np.array([np.cos(heading), np.sin(heading)])
        prediction[2] += self.rate * dt
        ranges = np.asarray(message.ranges)[::4]
        angles = message.angle_min + np.arange(0, len(message.ranges), 4) * message.angle_increment
        valid = np.isfinite(ranges) & (ranges > 0.15) & (ranges < min(message.range_max, 12.0))
        points = np.c_[ranges[valid] * np.cos(angles[valid]) + self.args.laser_offset,
                       ranges[valid] * np.sin(angles[valid])]
        tracking = self.last_fit_stamp is not None and 0.0 < stamp - self.last_fit_stamp < .75
        estimate, quality = self.field.register(prediction, points, tracking=tracking)
        quality['source'] = 'lidar_imu'
        quality['stamp'] = stamp
        self.status_pub.publish(String(data=json.dumps(quality)))
        self.previous_stamp = stamp
        if not quality['accepted']:
            self.pose = prediction
            self.velocity = predicted_speed
            self.tracking_frames = 0
            if self.args.ready_file:
                Path(self.args.ready_file).unlink(missing_ok=True)
            return
        estimate[2] = wrap_angle(estimate[2])
        if dt > 0.01:
            measured_speed = float(np.dot(estimate[:2] - previous[:2], [np.cos(heading), np.sin(heading)]) / dt)
            self.velocity = float(np.clip(0.65 * predicted_speed + 0.35 * measured_speed, -1, 10))
        self.pose = estimate
        self.last_fit_stamp = stamp
        self.last_publish = stamp
        self.tracking_frames += 1
        if self.tracking_frames < 4:
            return
        odom = Odometry()
        odom.header = copy.deepcopy(message.header)
        odom.header.frame_id = 'map'
        odom.child_frame_id = message.header.frame_id.rsplit('/', 1)[0] + '/base_link'
        odom.pose.pose.position.x, odom.pose.pose.position.y = map(float, estimate[:2])
        odom.pose.pose.orientation.z = math.sin(estimate[2] / 2)
        odom.pose.pose.orientation.w = math.cos(estimate[2] / 2)
        odom.twist.twist.linear.x = self.velocity
        odom.twist.twist.angular.z = self.rate
        for index, variance in ((0, 0.04), (7, 0.04), (35, 0.01)):
            odom.pose.covariance[index] = variance
            odom.twist.covariance[index] = variance
        self.registered_scan_pub.publish(message)
        self.odom_pub.publish(odom)
        pose = PoseStamped()
        pose.header = copy.deepcopy(odom.header)
        pose.pose = odom.pose.pose
        self.pose_pub.publish(pose)
        transform = TransformStamped()
        transform.header = copy.deepcopy(odom.header)
        transform.child_frame_id = odom.child_frame_id
        transform.transform.translation.x = float(estimate[0])
        transform.transform.translation.y = float(estimate[1])
        transform.transform.rotation = odom.pose.pose.orientation
        self.tf.sendTransform(transform)
        laser = TransformStamped()
        laser.header = copy.deepcopy(odom.header)
        laser.header.frame_id = odom.child_frame_id
        laser.child_frame_id = message.header.frame_id
        laser.transform.translation.x = self.args.laser_offset
        laser.transform.rotation.w = 1.0
        self.static_tf.sendTransform(laser)
        self.last_valid_wall_time = time.monotonic()
        if self.args.ready_file:
            Path(self.args.ready_file).touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map-yaml', required=True)
    parser.add_argument('--waypoints')
    parser.add_argument('--initial-pose', nargs=3, type=float, metavar=('X', 'Y', 'YAW'),
                        help='Known public configured start pose; never simulator runtime GT')
    parser.add_argument('--ready-file')
    parser.add_argument('--drive-arm-file')
    parser.add_argument('--laser-offset', type=float, default=0.27)
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = SensorLocalization(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        # A signal can invalidate a publisher while its callback is in progress.
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
