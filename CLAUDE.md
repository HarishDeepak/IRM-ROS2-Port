# CLAUDE.md — ros2-manip

ROS2 Humble port of the IRM1 manipulation pipeline from Pearl Lab (ROS Noetic).
Runs in Docker (Gazebo Classic + MoveIt2 + ros2_control).

---

## Repo Purpose

Portfolio demo showing Noetic → Humble migration:
- Same scene as IRM1: IAS lab table + 6 colored cubes + Franka Panda
- Same task: vision-based pick-and-place stacking
- Ported: spawn_cubes, perception node, stacking FSM

---

## Key Architecture

```
Gazebo Classic
  └── gazebo_ros2_control plugin
        └── controller_manager (auto-started when robot spawns)
              ├── joint_state_broadcaster → /joint_states
              └── panda_arm_controller   → /panda_arm_controller/follow_joint_trajectory

robot_state_publisher ← /joint_states → TF tree

MoveIt2 move_group ← /robot_description + MoveIt config
RViz2              ← /tf + MoveIt topics
```

---

## Packages

| Package | Type | Purpose |
|---------|------|---------|
| `franka_description` | ament_cmake | Panda URDF + meshes for Gazebo (with ros2_control block) |
| `manip_bringup` | ament_python | Launch, world, cube spawner, config |

---

## Launch

```bash
# Inside container
source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash
ros2 launch manip_bringup full_demo.launch.py
```

Sequence (sleep-based, TimerAction broken in Humble):
- t=0s: Gazebo + world
- t=0s: robot_state_publisher
- t=8s: spawn Panda → gazebo_ros2_control starts controller_manager
- t=15s: spawn joint_state_broadcaster
- t=16s: spawn panda_arm_controller
- t=0s: move_group + RViz2 (wait for robot_description)
- t=22s: spawn 6 cubes

---

## Known Issues / Tricks

### Docker rebuild needed after apt installs
Changes to `docker-compose.yml` env vars take effect immediately.
Changes to `Dockerfile` (apt, pip) require `docker compose build && docker compose up -d`.

### colcon build must source ROS first
`docker exec` doesn't run `.bashrc`, so:
```bash
docker exec <container> bash -c "source /opt/ros/humble/setup.bash && colcon build ..."
```

### console_scripts install to bin/ not lib/<pkg>/
`ros2 run manip_bringup spawn_cubes` → "No executable found".
Use `python3 -m manip_bringup.spawn_cubes` instead, or build with `--symlink-install`.

### GAZEBO_MODEL_PATH required for mesh resolution
spawn_entity.py converts package:// → model:// when package lookup fails.
Set before starting Gazebo:
```bash
export GAZEBO_MODEL_PATH=/ros2_ws/install/franka_description/share:$GAZEBO_MODEL_PATH
```

### URDF must not have <?xml?> header
gazebo_ros2_control passes URDF as `--param robot_description:=<?xml...` to RCL, which
chokes on `<?xml`. Remove the entire XML declaration from panda.urdf (use an HTML comment
as the first line instead).

### FrameAttachedToGraph — ROOT CAUSE: missing inertials
Gazebo 11 / sdformat9 requires at least one link with non-zero mass to select a
"canonical link" for the model frame graph. If ALL links have no `<inertial>` block,
sdformat9 can't attach the `__model__` frame vertex, giving:
  `Error Code 23: FrameAttachedToGraph error, Non-LINK vertex [__model__] disconnected`
Fix: add `<inertial>` (mass + inertia tensor) to every link in the URDF, including root.
Fixed links (panda_link8, panda_hand) can have a tiny placeholder mass.

### <mimic> joints not supported in sdformat9 URDF2SDF
panda_finger_joint2 had `<mimic joint="panda_finger_joint1"/>`.
sdformat9 silently corrupts the SDF model when mimic joints are present.
Fix: remove the `<mimic>` tag; command finger_joint2 independently via its own
`<command_interface>` in the `<ros2_control>` block.

### JointTrajectoryController for gripper (not GripperActionController)
Without mimic, both finger joints need independent control.
Use `joint_trajectory_controller/JointTrajectoryController` for `panda_hand_controller`
with both finger joints listed. MoveIt config must use `type: FollowJointTrajectory`
(not `GripperCommand`) — see `config/moveit_controllers.yaml`.

### gazebo_ros2_control vs demo.launch.py conflict
Both start a `/controller_manager`. Cannot run them together.
Solution: Don't use `demo.launch.py` — write own launch that uses Gazebo for hardware.

---

## File Map

```
src/
  franka_description/
    urdf/panda.urdf          ← Gazebo URDF with <ros2_control> block + plugin
    meshes/visual/*.dae      ← Panda arm visual meshes
    meshes/collision/*.stl   ← Panda arm collision meshes
  manip_bringup/
    launch/full_demo.launch.py     ← Main launch (Gazebo + MoveIt2 + cubes)
    worlds/ias_lab_table.world     ← IRM1 Pearl Lab table world
    manip_bringup/spawn_cubes.py   ← 6 colored cube spawner (ROS2 port)
    config/ros2_controllers.yaml   ← ros2_control controller definitions
    meshes/cube_*.dae              ← Colored cube meshes
docker/
  Dockerfile                 ← Ubuntu 22.04 + ROS2 Humble + MoveIt2 + Gazebo
  docker-compose.yml         ← X11 + software OpenGL env vars
ROS1_TO_ROS2_MIGRATION.md   ← Detailed ROS1→ROS2 mapping (read this first)
```

---

## Dependencies installed in container

```dockerfile
ros-humble-gazebo-ros-pkgs
ros-humble-moveit-resources-panda-moveit-config
ros-humble-gazebo-ros2-control      # key: replaces libgazebo_ros_control.so
ros-humble-cv-bridge
ros-humble-tf2-ros
ros-humble-tf2-geometry-msgs
libgl1-mesa-dri mesa-utils          # software rendering for Docker/WSL2
```

Add to Dockerfile:
```dockerfile
RUN apt-get install -y ros-humble-gazebo-ros2-control
```
