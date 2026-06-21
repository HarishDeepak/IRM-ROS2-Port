#!/usr/bin/env python3
"""Port of franka_zed_gazebo/scripts/spawn_cubes.py to ROS2.

Spawns 6 colored cubes on the IRM lab table via the Gazebo spawn_entity service.
Same positions/logic as IRM1 — 6 cubes randomly placed in 60% of table area.
"""
import numpy as np
import os
import rclpy
from rclpy.node import Node
from gazebo_msgs.srv import SpawnEntity
from geometry_msgs.msg import Pose, Point, Quaternion
from ament_index_python.packages import get_package_share_directory


def quaternion_from_euler(roll, pitch, yaw):
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]

# Same spawn area as IRM1 spawn_cubes.py
X_MIN, X_MAX = 0.30, 0.70
Y_MIN, Y_MAX = -0.15, 0.0
Z = 0.1           # Drop height; cubes fall and rest at z≈0.0225
NUM_CUBES = 6
MIN_DISTANCE = 0.10

CUBE_SDF = """\
<?xml version="1.0" ?>
<sdf version="1.6">
<model name='{name}'>
  <static>0</static>
  <link name='{name}'>
    <inertial>
      <mass>0.066</mass>
      <inertia>
        <ixx>2.218e-5</ixx><ixy>0</ixy><ixz>0</ixz>
        <iyy>2.218e-5</iyy><iyz>0</iyz><izz>2.218e-5</izz>
      </inertia>
    </inertial>
    <collision name='collision'>
      <geometry><box><size>0.045 0.045 0.045</size></box></geometry>
      <surface>
        <contact><ode><max_vel>0</max_vel><min_depth>0.003</min_depth></ode></contact>
        <friction><ode><mu>10</mu><mu2>10</mu2></ode></friction>
      </surface>
    </collision>
    <visual name='visual'>
      <geometry>
        <mesh><uri>file://{mesh_path}</uri></mesh>
      </geometry>
    </visual>
  </link>
</model>
</sdf>"""


class SpawnCubesNode(Node):
    def __init__(self):
        super().__init__('spawn_cubes')
        meshes_dir = os.path.join(
            get_package_share_directory('manip_bringup'), 'meshes'
        )
        self.client = self.create_client(SpawnEntity, '/spawn_entity')
        self.get_logger().info('Waiting for /spawn_entity ...')
        self.client.wait_for_service(timeout_sec=60.0)
        # Give Gazebo time to finish the model database fetch (blocks first spawn otherwise)
        import time; time.sleep(5.0)
        self.get_logger().info('Spawning cubes on table')

        np.random.seed()
        spawned = []
        i = 0
        attempts = 0
        while i < NUM_CUBES and attempts < 1000:
            x = np.random.uniform(X_MIN, X_MAX)
            y = np.random.uniform(Y_MIN, Y_MAX)
            attempts += 1
            if all(np.hypot(x - sx, y - sy) >= MIN_DISTANCE for sx, sy, _ in spawned):
                z_rot = np.random.uniform(0, 2 * np.pi)
                mesh = os.path.join(meshes_dir, f'cube_{i}.dae')
                self._spawn(i, x, y, Z, z_rot, mesh)
                spawned.append((x, y, Z))
                i += 1

        self.get_logger().info(f'Done — spawned {i} cubes')

    def _spawn(self, idx, x, y, z, z_rot, mesh_path):
        name = f'cube_{idx}'
        sdf = CUBE_SDF.format(name=name, mesh_path=mesh_path)
        q = quaternion_from_euler(0.0, 0.0, z_rot)
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.robot_namespace = ''
        req.initial_pose = Pose(
            position=Point(x=x, y=y, z=z),
            orientation=Quaternion(x=q[0], y=q[1], z=q[2], w=q[3]),
        )
        req.reference_frame = 'world'
        future = self.client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=30.0)
        ok = future.result() and future.result().success
        self.get_logger().info(
            f'{"OK" if ok else "FAIL"} {name} at ({x:.2f}, {y:.2f}, {z:.2f})'
        )


def main(args=None):
    rclpy.init(args=args)
    node = SpawnCubesNode()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
