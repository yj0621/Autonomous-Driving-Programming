#!/usr/bin/env python3
"""UI-only LaserScan projection; never publishes sensors or driving commands.

Use one executor thread and nonblocking TF lookups. RViz receives points already
in its fixed frame, bypassing the LaserScan display's asynchronous TF wait path.
"""
import argparse
import math

import numpy as np


def project_ranges(ranges, angle_min, angle_increment, range_min, range_max, translation, quaternion):
    ranges = np.asarray(ranges, dtype=float)
    angles = angle_min + np.arange(len(ranges)) * angle_increment
    valid = np.isfinite(ranges) & (ranges >= range_min) & (ranges <= range_max)
    points = np.c_[ranges[valid]*np.cos(angles[valid]), ranges[valid]*np.sin(angles[valid]),
                   np.zeros(int(valid.sum()))]
    x, y, z, w = quaternion
    norm = math.sqrt(x*x+y*y+z*z+w*w)
    if norm == 0:
        raise ValueError('invalid zero TF quaternion')
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    rotation = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    return np.asarray(points @ rotation.T + translation, dtype='<f4')


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan, PointCloud2, PointField
    from tf2_ros import Buffer, TransformException, TransformListener
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan-topic', required=True)
    parser.add_argument('--output-topic', required=True)
    parser.add_argument('--fixed-frame', required=True)
    args = parser.parse_args()
    rclpy.init()

    class Projector(Node):
        def __init__(self):
            super().__init__('rviz_scan_projection_' + str(__import__('os').getpid()))
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self, spin_thread=False)
            self.latest = None
            self.sent_stamp = None
            # RViz configs commonly request reliable delivery. A reliable UI
            # publisher also supports best-effort subscribers.
            self.publisher = self.create_publisher(PointCloud2, args.output_topic, 10)
            self.create_subscription(LaserScan, args.scan_topic, self.on_scan, qos_profile_sensor_data)
            self.create_timer(.03, self.publish_latest)

        def on_scan(self, scan):
            self.latest = scan

        def publish_latest(self):
            scan = self.latest
            if scan is None:
                return
            stamp = (scan.header.stamp.sec, scan.header.stamp.nanosec)
            if stamp == self.sent_stamp:
                return
            try:
                transform = self.buffer.lookup_transform(
                    args.fixed_frame, scan.header.frame_id, rclpy.time.Time.from_msg(scan.header.stamp))
            except TransformException:
                return  # No wait/future and no stalled ROS/Qt callback.
            t, q = transform.transform.translation, transform.transform.rotation
            points = project_ranges(scan.ranges, scan.angle_min, scan.angle_increment,
                                    scan.range_min, scan.range_max, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
            cloud = PointCloud2()
            cloud.header.stamp = scan.header.stamp
            cloud.header.frame_id = args.fixed_frame
            cloud.height, cloud.width = 1, len(points)
            cloud.fields = [PointField(name=name, offset=offset, datatype=PointField.FLOAT32, count=1)
                            for name, offset in (('x', 0), ('y', 4), ('z', 8))]
            cloud.is_bigendian = False
            cloud.point_step, cloud.row_step = 12, 12*len(points)
            cloud.is_dense = True
            cloud.data = points.tobytes()
            self.publisher.publish(cloud)
            if self.sent_stamp is None:
                self.get_logger().info(f'First projected scan: {args.scan_topic} -> {args.output_topic}, '
                                       f'frame={args.fixed_frame}, points={len(points)}; UI only')
            self.sent_stamp = stamp

    node = Projector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
