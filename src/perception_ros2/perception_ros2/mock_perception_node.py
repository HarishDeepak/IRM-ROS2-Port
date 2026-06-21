#!/usr/bin/env python3
"""Mock perception node for simulation testing without real sensor hardware.

Publishes a hardcoded PoseArray of cube positions so the motion node can be
tested end-to-end in Gazebo without ZED2i or SAM.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray


class MockPerceptionNode(Node):
    def __init__(self):
        super().__init__("mock_perception_node")
        self.pub = self.create_publisher(PoseArray, "/detected_cube_poses", 10)
        self.timer = self.create_timer(2.0, self.publish_cubes)
        self.get_logger().info("Mock perception node ready — publishing fake cube poses every 2s")

    def publish_cubes(self):
        msg = PoseArray()
        msg.header.frame_id = "panda_link0"
        msg.header.stamp = self.get_clock().now().to_msg()

        cube_positions = [
            (0.40,  0.10, 0.05),
            (0.40, -0.10, 0.05),
            (0.50,  0.00, 0.05),
        ]
        for x, y, z in cube_positions:
            pose = Pose()
            pose.position.x = x
            pose.position.y = y
            pose.position.z = z
            pose.orientation.w = 1.0
            msg.poses.append(pose)

        self.pub.publish(msg)
        self.get_logger().info(f"Published {len(msg.poses)} mock cube poses")


def main(args=None):
    rclpy.init(args=args)
    node = MockPerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
