# franka-ros2-humble

Port of the IRM1 Franka Panda manipulation pipeline from **ROS Noetic → ROS2 Humble**.

Original: [IRM1 project](https://github.com/HarishDeepak/irobman_project) (PEARL Lab, TU Darmstadt).
Ported: Gazebo Classic simulation with `ros2_control`, MoveIt2 motion planning, Docker on Ubuntu 22.04.

---

## Demo

Franka Panda arm in Gazebo Classic holding a ready pose, with 6 coloured cubes on a table.
MoveIt2 motion planning available in RViz2.

**Gazebo** (grey STL mesh, physics + ros2_control) | **RViz2** (DAE mesh, MoveIt2 planning)

---

## Architecture

```
Gazebo Classic
  └── gazebo_ros2_control plugin
        └── controller_manager
              ├── joint_state_broadcaster  →  /joint_states
              └── panda_arm_controller     →  FollowJointTrajectory (effort PID)

robot_state_publisher  ←  /joint_states  →  /tf
MoveIt2 move_group     ←  /robot_description + SRDF
RViz2                  ←  /tf + MoveIt2 topics
```

### Packages

| Package | Description |
|---|---|
| `franka_description` | Panda URDF with `<ros2_control>` block and `gazebo_ros2_control` plugin |
| `manip_bringup` | Launch file, world, cube spawner, controller and MoveIt2 config |
| `manip_interfaces` | Custom messages: `TrackedCube`, `TrackedCubeArray` |
| `perception_ros2` | Ported perception node (RANSAC + DBSCAN + ICP) — not yet integrated |
| `motion_ros2` | Ported motion FSM (MoveIt2 pick-and-place) — not yet integrated |

---

## Quick Start

### Prerequisites

- Docker Desktop with WSL2 backend (Windows 11) or Docker on Ubuntu 22.04
- VcXsrv / XLaunch for X11 display forwarding (Windows), or XWayland (Linux)
- Set `DISPLAY` environment variable before starting the container

### 1 — Build the image (first time only, ~10 min)

```bash
cd docker/
docker compose build
```

### 2 — Start the container

```bash
docker compose up -d
```

### 3 — Build the ROS2 workspace

```bash
docker exec ros2_manip bash -c "source /opt/ros/humble/setup.bash && cd /ros2_ws && colcon build --symlink-install"
```

### 4 — Launch

```bash
docker exec -it ros2_manip bash
source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash
ros2 launch manip_bringup full_demo.launch.py
```

Gazebo and RViz2 open automatically. The arm moves to the ready pose (~30 s after launch).

---

## ROS1 → ROS2 Migration Notes

| Concept | ROS Noetic | ROS2 Humble |
|---|---|---|
| Build | `catkin_make` | `colcon build` |
| Node | `rospy.init_node()` | `class Node(rclpy.node.Node)` |
| Publisher | `rospy.Publisher()` | `self.create_publisher()` |
| Parameters | `rospy.get_param()` | `declare_parameter()` + `get_parameter()` |
| TF | `tf.TransformListener()` | `tf2_ros.TransformListener(buffer, node)` |
| MoveIt | `moveit_commander` | `moveit_py` |
| Launch | XML `.launch` | Python `.launch.py` |
| Hardware interface | `libgazebo_ros_control.so` | `gazebo_ros2_control/GazeboSystem` |
| Joint control | `PositionJointInterface` | `JointTrajectoryController` + effort PID |

Key Gazebo porting issues resolved:

- **sdformat9 inertials**: all URDF links need `<inertial>` blocks or sdformat9 raises `FrameAttachedToGraph` error
- **`<mimic>` joints**: silently corrupt the SDF in sdformat9 — removed, both fingers commanded independently
- **`gazebo_ros2_control` plugin path**: must explicitly set `GAZEBO_PLUGIN_PATH=/opt/ros/humble/lib` in the launch command; ament hooks do not propagate into `ExecuteProcess` subshells
- **URDF fetch**: `gazebo_ros2_control` v0.4.10 fetches the robot description from `robot_state_publisher/get_parameters` at spawn time — robot spawn must wait for that service
- **World joint**: Panda base needs `<joint type="fixed"><parent link="world"/>` in the URDF, otherwise the robot is free-floating and falls under gravity
- **Effort vs position interface**: `SetPosition()` (position interface) stops commanding when the JTC goes idle — switched to effort interface with PID gains so the arm holds pose continuously

---

## Docker image contents

Base: `moveit/moveit2:humble-release`

Added:
```
ros-humble-gazebo-ros-pkgs
ros-humble-gazebo-ros2-control
ros-humble-moveit-resources-panda-moveit-config
ros-humble-ros2controlcli
ros-humble-cv-bridge
ros-humble-tf2-ros
ros-humble-tf2-geometry-msgs
libgl1-mesa-dri  mesa-utils        # software OpenGL for Docker/WSL2
python3-colcon-common-extensions
```
