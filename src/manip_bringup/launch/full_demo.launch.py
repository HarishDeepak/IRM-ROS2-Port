"""Full demo launch — Gazebo Classic + MoveIt2 + RViz2.

Sequence:
  t=0      Gazebo world, robot_state_publisher, static_tf, move_group, rviz2
  t=Gazebo  spawn_robot: polls /spawn_entity service, then spawns panda URDF
  t=spawn+0 spawn_controllers: spawner has built-in controller_manager wait — runs
             joint_state_broadcaster → panda_arm_controller → panda_hand_controller
             then sends ready-pose trajectory so arm holds correct position
  t=arm_up  spawn_cubes: polls ros2 topic for joint_states, then drops 6 cubes

Key notes:
  - raw URDF (no xacro) used for robot_state_publisher and Gazebo spawn to avoid
    the <?xml?> header that gazebo_ros2_control's RCL parser cannot handle
  - package:// mesh URIs rewritten to file:// for Gazebo mesh renderer
  - spawner flags: do NOT pass -t or --controller-manager-timeout — in Humble
    -t means --controller-type (a string param); passing an integer crashes Gazebo
"""
import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from moveit_configs_utils import MoveItConfigsBuilder

PKG      = get_package_share_directory('manip_bringup')
MV_PKG   = get_package_share_directory('moveit_resources_panda_moveit_config')
URDF_PATH     = '/ros2_ws/install/franka_description/share/franka_description/urdf/panda.urdf'
MR_SHARE      = '/opt/ros/humble/share/moveit_resources_panda_description'
GAZEBO_URDF   = '/tmp/panda_gazebo.urdf'

READY_JOINTS = '[panda_joint1,panda_joint2,panda_joint3,panda_joint4,panda_joint5,panda_joint6,panda_joint7]'
READY_POSE   = '[0.0,-0.785,0.0,-2.356,0.0,1.571,0.785]'


def generate_launch_description():
    world = os.path.join(PKG, 'worlds', 'ias_lab_table.world')

    with open(URDF_PATH) as f:
        urdf_raw = f.read()

    # Gazebo spawn URDF: two rewrites so gzclient actually renders the robot.
    # 1. package:// → file:// (Gazebo doesn't resolve ROS package URIs)
    # 2. visual DAE → visual STL: OGRE fails to load the complex COLLADA DAE files via
    #    file:// URIs because it can't resolve their internal relative texture/resource
    #    references without a registered OGRE resource root. STL files have no such
    #    dependencies and load reliably. RViz still uses the original DAE via robot_state_publisher.
    urdf_gazebo = urdf_raw.replace(
        'package://moveit_resources_panda_description/',
        f'file://{MR_SHARE}/')
    urdf_gazebo = urdf_gazebo.replace(
        '/meshes/visual/', '/meshes/collision/').replace('.dae"', '.stl"')
    with open(GAZEBO_URDF, 'w') as f:
        f.write(urdf_gazebo)

    moveit_config = (
        MoveItConfigsBuilder('moveit_resources_panda')
        .robot_description(file_path=URDF_PATH)
        .robot_description_semantic(file_path=os.path.join(MV_PKG, 'config', 'panda.srdf'))
        .trajectory_execution(file_path=os.path.join(PKG, 'config', 'moveit_controllers.yaml'))
        .planning_pipelines(pipelines=['ompl', 'chomp', 'pilz_industrial_motion_planner'])
        .to_moveit_configs()
    )

    # ── 1. Gazebo ────────────────────────────────────────────────────────────────
    # Two explicit exports are needed even after sourcing setup.bash:
    #   GAZEBO_PLUGIN_PATH — ament hook doesn't export reliably in ExecuteProcess subshells,
    #                        so libgazebo_ros2_control.so won't be found without it.
    #   GAZEBO_MODEL_PATH  — needed so mesh package:// → model:// fallback resolves correctly.
    gazebo = ExecuteProcess(
        cmd=['bash', '-c',
             f'source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash && '
             f'[ -f /usr/share/gazebo/setup.sh ] && source /usr/share/gazebo/setup.sh; '
             f'export GAZEBO_PLUGIN_PATH=/opt/ros/humble/lib:${{GAZEBO_PLUGIN_PATH}} && '
             f'export GAZEBO_MODEL_PATH=/ros2_ws/install/franka_description/share:${{GAZEBO_MODEL_PATH}} && '
             f'gazebo --verbose "{world}" -s libgazebo_ros_factory.so -s libgazebo_ros_init.so'],
        output='screen')

    # ── 2. robot_state_publisher (raw URDF, no <?xml?> header) ───────────────────
    rsp = Node(package='robot_state_publisher', executable='robot_state_publisher',
               output='screen', parameters=[{'robot_description': urdf_raw}])

    # ── 4. Spawn robot ───────────────────────────────────────────────────────────
    # gazebo_ros2_control v0.4.10 fetches the URDF by calling robot_state_publisher's
    # get_parameters service at spawn time. Must wait for BOTH:
    #   /spawn_entity                          — Gazebo ROS bridge is up
    #   /robot_state_publisher/get_parameters  — rsp node is fully registered
    # Without the second wait, the plugin gets an empty URDF and the controller_manager
    # never creates → spawner waits forever → no joint_states → wrong RViz pose.
    spawn_robot = ExecuteProcess(
        cmd=['bash', '-c',
             f'source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash && '
             f'echo "[robot] waiting for /spawn_entity..." && '
             f'until ros2 service list 2>/dev/null | grep -q /spawn_entity; do sleep 2; done && '
             f'echo "[robot] waiting for robot_state_publisher..." && '
             f'until ros2 service list 2>/dev/null | grep -q robot_state_publisher/get_parameters; do sleep 1; done && '
             f'sleep 1 && '
             f'echo "[robot] spawning panda" && '
             f'ros2 run gazebo_ros spawn_entity.py -file {GAZEBO_URDF} -entity panda -x 0 -y 0 -z 0'],
        output='screen')

    # ── 5. Spawn controllers ─────────────────────────────────────────────────────
    # The spawner has a built-in wait loop for controller_manager — no extra polling
    # needed here.  Run sequentially (&&) so jsb publishes joint_states before the
    # arm controller reads initial positions, avoiding a NaN race.
    # IMPORTANT: do NOT pass -t or --controller-manager-timeout flags — see file header.
    _goal = (f'"{{trajectory:{{joint_names:{READY_JOINTS},'
             f'points:[{{positions:{READY_POSE},'
             f'time_from_start:{{sec:5,nanosec:0}}}}]}}}}"')
    spawn_controllers = ExecuteProcess(
        cmd=['bash', '-c',
             'source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash && '
             'echo "[ctrl] spawning joint_state_broadcaster" && '
             'ros2 run controller_manager spawner joint_state_broadcaster && '
             'echo "[ctrl] spawning panda_arm_controller" && '
             'ros2 run controller_manager spawner panda_arm_controller && '
             'echo "[ctrl] spawning panda_hand_controller" && '
             'ros2 run controller_manager spawner panda_hand_controller && '
             'echo "[ctrl] sending ready-pose trajectory" && '
             'sleep 3 && '
             f'ros2 action send_goal /panda_arm_controller/follow_joint_trajectory '
             f'control_msgs/action/FollowJointTrajectory {_goal}'],
        output='screen')

    # ── 6. MoveIt move_group ─────────────────────────────────────────────────────
    move_group = Node(package='moveit_ros_move_group', executable='move_group',
                      output='screen', parameters=[moveit_config.to_dict()],
                      arguments=['--ros-args', '--log-level', 'info'])

    # ── 7. RViz2 ─────────────────────────────────────────────────────────────────
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2', output='log',
                arguments=['-d', os.path.join(MV_PKG, 'launch', 'moveit.rviz')],
                parameters=[moveit_config.robot_description,
                             moveit_config.robot_description_semantic,
                             moveit_config.planning_pipelines,
                             moveit_config.robot_description_kinematics])

    # ── 8. Spawn cubes ───────────────────────────────────────────────────────────
    # Wait until /joint_states has a publisher (not just a subscriber).
    # ros2 topic list shows the topic as soon as robot_state_publisher subscribes to it —
    # that's before joint_state_broadcaster is up. Check publisher count instead.
    spawn_cubes = ExecuteProcess(
        cmd=['bash', '-c',
             'source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash && '
             'echo "[cubes] waiting for joint_state_broadcaster publisher..." && '
             'until ros2 topic info /joint_states 2>/dev/null | grep -q "Publisher count: [1-9]"; '
             '  do sleep 3; done && '
             'echo "[cubes] spawning" && '
             'python3 -m manip_bringup.spawn_cubes'],
        output='screen')

    return LaunchDescription([
        gazebo, rsp, spawn_robot, spawn_controllers,
        move_group, rviz, spawn_cubes,
    ])
