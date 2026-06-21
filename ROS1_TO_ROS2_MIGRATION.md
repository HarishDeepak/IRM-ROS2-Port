# ROS1 → ROS2 Migration Reference

This file documents every concept, package, and pattern that changed when porting the IRM1 pipeline
(ROS Noetic / Gazebo 11) to ROS2 Humble. Each entry covers what the old thing was, what replaces it,
and why.

---

## Control Architecture

### `libgazebo_ros_control.so` → `libgazebo_ros2_control.so`

| | ROS1 (Noetic) | ROS2 (Humble) |
|---|---|---|
| Plugin filename | `libgazebo_ros_control.so` | `libgazebo_ros2_control.so` |
| Package | `ros-noetic-gazebo-ros-control` | `ros-humble-gazebo-ros2-control` |
| Hardware sim type | `franka_gazebo/FrankaHWSim` | `gazebo_ros2_control/GazeboSystem` |
| URDF block | `<transmission>` + `<hardwareInterface>` | `<ros2_control>` block |
| Controller manager | `ros_control` | `ros2_control` (controller_manager) |

**URDF diff:**
```xml
<!-- ROS1 — REMOVE THIS -->
<gazebo>
  <plugin filename="libgazebo_ros_control.so" name="gazebo_ros_control">
    <robotSimType>franka_gazebo/FrankaHWSim</robotSimType>
  </plugin>
</gazebo>

<!-- ROS2 — ADD THIS -->
<ros2_control name="GazeboSystem" type="system">
  <hardware>
    <plugin>gazebo_ros2_control/GazeboSystem</plugin>
  </hardware>
  <joint name="panda_joint1">
    <command_interface name="position"/>
    <state_interface name="position"/>
    <state_interface name="velocity"/>
  </joint>
  <!-- ... all joints ... -->
</ros2_control>
<gazebo>
  <plugin filename="libgazebo_ros2_control.so" name="gazebo_ros2_control">
    <parameters>/path/to/ros2_controllers.yaml</parameters>
  </plugin>
</gazebo>
```

**How gazebo_ros2_control works:**
When Gazebo spawns the robot, the plugin starts a `controller_manager` node automatically.
You then spawn controllers (joint_state_broadcaster, arm_controller) via `ros2 run controller_manager spawner`.

---

### `ros_control` → `ros2_control`

| Concept | ROS1 | ROS2 |
|---|---|---|
| Hardware interface | `hardware_interface/EffortJointInterface` | `position`, `velocity`, `effort` command/state interfaces |
| Controller types | `effort_controllers/JointPositionController` | `joint_trajectory_controller/JointTrajectoryController` |
| Controller manager | `ros_control` | `controller_manager` package |
| Spawning controllers | `controller_spawner` node | `ros2 run controller_manager spawner <name>` |
| YAML namespace | flat | `controller_manager.ros__parameters` |

**ros2_controllers.yaml structure (ROS2):**
```yaml
controller_manager:
  ros__parameters:
    update_rate: 100
    panda_arm_controller:
      type: joint_trajectory_controller/JointTrajectoryController
    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster

panda_arm_controller:
  ros__parameters:
    command_interfaces: [position]
    state_interfaces: [position, velocity]
    joints: [panda_joint1, ..., panda_joint7]
```

---

## Python API Changes

### Node lifecycle

```python
# ROS1
import rospy
rospy.init_node('my_node')
rospy.loginfo('hello')
rospy.spin()

# ROS2
import rclpy
from rclpy.node import Node
class MyNode(Node):
    def __init__(self):
        super().__init__('my_node')
        self.get_logger().info('hello')
rclpy.init()
node = MyNode()
rclpy.spin(node)
```

### Publishers / Subscribers

```python
# ROS1
pub = rospy.Publisher('/topic', MsgType, queue_size=10)
sub = rospy.Subscriber('/topic', MsgType, callback)

# ROS2
pub = self.create_publisher(MsgType, '/topic', 10)
sub = self.create_subscription(MsgType, '/topic', callback, 10)
```

### Services

```python
# ROS1
from franka_gazebo.srv import SpawnEntity
client = rospy.ServiceProxy('/spawn_entity', SpawnEntity)
client(request)

# ROS2
from gazebo_msgs.srv import SpawnEntity
client = self.create_client(SpawnEntity, '/spawn_entity')
client.wait_for_service()
future = client.call_async(request)
rclpy.spin_until_future_complete(self, future, timeout_sec=30.0)
result = future.result()
```

### tf_transformations

```python
# ROS1
from tf.transformations import quaternion_from_euler

# ROS2 option A — install ros-humble-tf-transformations (sometimes unavailable)
from tf_transformations import quaternion_from_euler

# ROS2 option B — inline numpy (no dependency, used in this project)
def quaternion_from_euler(roll, pitch, yaw):
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    return [sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy,
            cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy]
```

---

## Build System

| | ROS1 (catkin) | ROS2 (colcon/ament) |
|---|---|---|
| Build command | `catkin_make` | `colcon build` |
| Source workspace | `source devel/setup.bash` | `source install/setup.bash` |
| Python packages | `setup.py` + catkin macros | `setup.py` with `ament_python` |
| C++ packages | `catkin_cmake` | `ament_cmake` |
| Launch files | XML `.launch` | Python `.launch.py` |
| Entry points | `catkin_install_python(PROGRAMS ...)` | `entry_points={'console_scripts': [...]}` |
| Package format | `package.xml` format 2 | format 3 |

**Known colcon bug in this image:** Console scripts install to `bin/` not `lib/<pkg>/`
with non-symlink builds. Workaround: `colcon build --symlink-install` OR call
`python3 -m package.module` directly instead of `ros2 run`.

---

## Launch Files

### TimerAction + IncludeLaunchDescription (broken in Humble)

```python
# ROS1-style timing — DO NOT USE in Humble, timer never fires
from launch.actions import TimerAction, IncludeLaunchDescription
timer = TimerAction(period=5.0, actions=[IncludeLaunchDescription(...)])

# Working alternative — bash sleep inside ExecuteProcess
from launch.actions import ExecuteProcess
node = ExecuteProcess(
    cmd=['bash', '-c', 'sleep 5 && ros2 launch my_pkg demo.launch.py'],
    output='screen',
)
```

---

## Mesh / Model URIs

### package:// URI resolution in Gazebo Classic

Gazebo Classic does NOT natively understand `package://` URIs. The `gazebo_ros`
plugin converts them, but only when the ROS workspace is sourced in Gazebo's process.

**Problem:** `spawn_entity.py` can fall back to `model://franka_description/...`
when it can't resolve `package://franka_description/...`.

**Fix:** Set `GAZEBO_MODEL_PATH` so Gazebo can find `model://` URIs:
```bash
export GAZEBO_MODEL_PATH=/ros2_ws/install/franka_description/share:$GAZEBO_MODEL_PATH
```
This lets Gazebo find `model://franka_description/meshes/visual/link0.dae`
→ `/ros2_ws/install/franka_description/share/franka_description/meshes/visual/link0.dae`

---

## OpenGL / RViz2 in Docker

RViz2 crashes with `GLX: Failed to create context` in Docker without GPU passthrough.

**Fix:** Force CPU software rendering via llvmpipe:
```yaml
# docker-compose.yml
environment:
  - LIBGL_ALWAYS_SOFTWARE=1
  - GALLIUM_DRIVER=llvmpipe
  - MESA_GL_VERSION_OVERRIDE=3.3
```
```dockerfile
# Dockerfile
RUN apt-get install -y libgl1-mesa-dri mesa-utils
```
`LIBGL_ALWAYS_INDIRECT=1` does NOT work — it still tries hardware GLX context.

---

## Gazebo spawn_entity encoding bug

**Problem:** lxml (used by `spawn_entity.py`) rejects URDF with `encoding="utf-8"`
in the XML declaration when the URDF is parsed as a Python string:
```
ValueError: Unicode strings with encoding declaration are not supported
```
**Fix:** Remove `encoding="utf-8"` from line 1 of the URDF:
```xml
<!-- Wrong -->
<?xml version="1.0" encoding="utf-8"?>
<!-- Correct -->
<?xml version="1.0"?>
```

---

## MoveIt

| | MoveIt 1 (ROS1) | MoveIt 2 (ROS2) |
|---|---|---|
| Python API | `moveit_commander` | `moveit_py` (or action clients) |
| Config builder | `moveit_setup_assistant` | `MoveItConfigsBuilder` (Python) |
| Launch style | XML + `move_group.launch` | `demo.launch.py` + `MoveItConfigsBuilder` |
| Hardware | `ros_control` | `ros2_control` |

For Gazebo simulation, use `MoveItConfigsBuilder` with your Gazebo URDF as `robot_description`
and borrow semantic config (SRDF, kinematics, planners) from `moveit_resources_panda_moveit_config`.

---

## Gazebo FrameAttachedToGraph Error — Missing Inertials

**Error:**
```
[Err] [Model.cc:123] Error Code 23 Msg: FrameAttachedToGraph error,
Non-LINK vertex with name [__model__] is disconnected; it should have
1 outgoing edge in MODEL attached_to graph.
```

**Root cause:** sdformat9 (Gazebo 11 / ROS2 Humble) requires at least one link with
non-zero `<inertial>` mass so it can select a "canonical link" for the model frame.
The moveit_resources panda URDF has NO inertial blocks — it's a planning-only URDF,
not a simulation URDF. When all links have zero/no mass, sdformat9 can't attach the
`__model__` frame, producing this error. The robot spawns but is invisible and physics-dead.

**Diagnosis:** Use `urdf_parser_py` to check:
```python
from urdf_parser_py.urdf import URDF
robot = URDF.from_xml_file('panda.urdf')
for l in robot.links:
    print(l.name, l.inertial is not None)
```

**Fix:** Add `<inertial>` to every link (even fixed-joint children, for safety):
```xml
<link name="panda_link1">
  ...
  <inertial>
    <origin xyz="0.0 -0.024 -0.113" rpy="0 0 0"/>
    <mass value="4.97"/>
    <inertia ixx="0.070" ixy="0.0" ixz="0.0" iyy="0.071" iyz="0.019" izz="0.009"/>
  </inertial>
</link>
```

Values don't need to be perfectly accurate for position-controlled Gazebo demo —
just non-zero. Use approximate Panda masses (link1≈5kg, link4≈3.6kg, fingers≈0.015kg).

---

## Mimic Joints in sdformat9 / Gazebo Classic

**Problem:** URDF `<mimic>` joints are not supported in sdformat9's URDF→SDF conversion.
panda_finger_joint2 had `<mimic joint="panda_finger_joint1"/>` — when sdformat9 sees this,
it silently corrupts the SDF model (no error message, but the model is broken).

**Symptom:** Looks the same as missing inertials — robot invisible, joints dead.

**Fix:** Remove the `<mimic>` tag entirely. Command finger_joint2 independently via its own
`<command_interface>` in the `<ros2_control>` block. Use `JointTrajectoryController` for
the hand controller (instead of `GripperActionController`) so both fingers are listed.

**Note in ROS1:** mimic joints worked because ROS1's `ros_control` handled them via
transmission elements. In ROS2, `gazebo_ros2_control/GazeboSystem` does not replicate
mimic behavior, and sdformat doesn't propagate it to the SDF model either.

---

## GripperActionController → JointTrajectoryController (for two-finger gripper)

**ROS1 approach:** One finger commanded by `franka_gripper/GraspAction`, other follows via mimic.

**ROS2 without mimic:**
- Use `joint_trajectory_controller/JointTrajectoryController` for `panda_hand_controller`
- List both finger joints:
  ```yaml
  panda_hand_controller:
    ros__parameters:
      joints: [panda_finger_joint1, panda_finger_joint2]
  ```
- MoveIt config (`moveit_controllers.yaml`) must use `type: FollowJointTrajectory`
  (not `GripperCommand`) for the hand controller.
