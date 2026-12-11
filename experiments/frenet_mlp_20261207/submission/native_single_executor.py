"""DIAGNOSTIC: run the unmodified supplied GymBridge class in a standard ROS executor.

No subclass, no overridden callback, no physics stepping or timer changes, no
extra GT publication. Never certify the official submission from this alone.
"""
import rclpy
from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
from f1tenth_gym_ros.gym_bridge import GymBridge

def main():
    rclpy.init()
    node = GymBridge()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
