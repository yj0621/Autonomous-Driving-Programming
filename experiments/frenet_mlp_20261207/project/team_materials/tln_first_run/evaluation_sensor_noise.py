"""Fixed offline stress profile for the simulated IMU and estimated odometry."""
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class SensorNoise(Node):
    def __init__(self):
        super().__init__('evaluation_sensor_noise')
        self.imu_rng = np.random.default_rng(901)
        self.odom_rng = np.random.default_rng(902)
        self.pose_noise = np.zeros(3)
        self.noisy_imu = self.create_publisher(Imu,'/evaluation/noisy_imu',10)
        self.noisy_odom = self.create_publisher(Odometry,'/localization/odom',10)
        self.clean_imu = self.create_subscription(
            Imu,'/vesc/sensors/imu/raw',self.imu,qos_profile_sensor_data)
        self.clean_odom = self.create_subscription(
            Odometry,'/evaluation/sensor_odom',self.odom,10)
        self.get_logger().info('Fixed stress profile active. No simulator truth subscriptions.')

    def imu(self,message):
        rate, acceleration = self.imu_rng.normal(0.,[.025,.10])
        message.angular_velocity.z += float(rate)
        message.linear_acceleration.x += float(acceleration)
        self.noisy_imu.publish(message)

    def odom(self,message):
        self.pose_noise = .85*self.pose_noise + math.sqrt(1.-.85**2)*self.odom_rng.normal(
            0.,[.012,.012,.012])
        dx,dy,dyaw = self.pose_noise
        dv,domega = self.odom_rng.normal(0.,[.035,.025])
        message.pose.pose.position.x += float(dx)
        message.pose.pose.position.y += float(dy)
        q = message.pose.pose.orientation
        sn,cs = math.sin(dyaw/2),math.cos(dyaw/2)
        x,y,z,w = q.x,q.y,q.z,q.w
        q.x = cs*x-sn*y
        q.y = cs*y+sn*x
        q.z = cs*z+sn*w
        q.w = cs*w-sn*z
        message.twist.twist.linear.x += float(dv)
        message.twist.twist.angular.z += float(domega)
        self.noisy_odom.publish(message)


def main():
    rclpy.init()
    node = SensorNoise()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
