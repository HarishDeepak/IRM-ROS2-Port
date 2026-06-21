"""Launch file for cube stacking — motion node + MoveIt2 panda demo.

Usage (inside container):
  ros2 launch moveit_resources_panda_moveit_config demo.launch.py &
  ros2 run perception_ros2 mock_perception_node &
  ros2 launch motion_ros2 stack_cubes.launch.py
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("pose_topic",   default_value="/detected_cube_poses"),
        DeclareLaunchArgument("arm_group",    default_value="panda_arm"),
        DeclareLaunchArgument("eef_link",     default_value="panda_hand_tcp"),
        DeclareLaunchArgument("tower_x",      default_value="nan"),
        DeclareLaunchArgument("tower_y",      default_value="nan"),
        DeclareLaunchArgument("cube_size",    default_value="0.045"),

        Node(
            package="motion_ros2",
            executable="stacking_node",
            name="franka_cube_stacker",
            output="screen",
            parameters=[{
                "pose_topic":  LaunchConfiguration("pose_topic"),
                "arm_group":   LaunchConfiguration("arm_group"),
                "eef_link":    LaunchConfiguration("eef_link"),
                "tower_x":     LaunchConfiguration("tower_x"),
                "tower_y":     LaunchConfiguration("tower_y"),
                "cube_size":   LaunchConfiguration("cube_size"),
            }],
        ),
    ])
