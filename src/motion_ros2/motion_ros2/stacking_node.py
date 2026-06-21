#!/usr/bin/env python3
"""Stack cubes detected by perception from a single perception snapshot.

Ported from IRM1 (ROS Noetic) to ROS2 Humble.
Key changes vs. original stacking_node.py:
  - rospy → rclpy; class inherits from rclpy.node.Node
  - moveit_commander → moveit_py (MoveIt2 Python API)
  - actionlib → rclpy.action.ActionClient
  - franka_gripper.msg → franka_msgs.action (franka_ros2)
  - tf.transformations → tf_transformations
  - rospy.wait_for_message → manual Future-based wait
  - rospy.Duration / rospy.Time → rclpy equivalents
  - All FSM logic, geometry math, scene management: unchanged
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import rclpy
import tf2_ros
import tf_transformations as tf_trans
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node

# MoveIt2 Python bindings
from moveit.planning import MoveItPy
from moveit.core.robot_state import RobotState

# Franka gripper actions (franka_ros2)
# Falls back gracefully if franka_ros2 is not installed (simulation without real gripper)
try:
    from franka_msgs.action import Grasp, Move
    _FRANKA_AVAILABLE = True
except ImportError:
    _FRANKA_AVAILABLE = False


@dataclass
class CubeState:
    """Internal cube representation in the planning frame."""
    name: str
    center: np.ndarray
    quaternion: Tuple[float, float, float, float]
    yaw: float
    original_index: int


class FrankaCubeStacker(Node):
    """Stack all detected cubes into a single tower using one frozen perception snapshot."""

    def __init__(self) -> None:
        super().__init__("franka_cube_stacker")

        # ── Parameters (same names as IRM1 launch args) ──────────────────────
        self._declare("pose_topic",              "/detected_cube_poses")
        self._declare("arm_group",               "panda_arm")
        self._declare("hand_group",              "panda_hand")
        self._declare("eef_link",                "panda_hand_tcp")
        self._declare("robot_base_x",            0.0)
        self._declare("robot_base_y",            0.0)
        self._declare("cube_size",               0.045)
        self._declare("approach_height",         0.10)
        self._declare("travel_clearance",        0.16)
        self._declare("place_clearance",         0.012)
        self._declare("scene_margin",            0.006)
        self._declare("tower_candidate_clearance", 0.12)
        self._declare("gripper_open_width",      0.08)
        self._declare("gripper_speed",           0.08)
        self._declare("gripper_force",           25.0)
        self._declare("grasp_epsilon_inner",     0.006)
        self._declare("grasp_epsilon_outer",     0.006)
        self._declare("planning_time",           10.0)
        self._declare("planning_attempts",       10)
        self._declare("velocity_scaling",        0.15)
        self._declare("acceleration_scaling",    0.10)
        self._declare("position_tolerance",      0.005)
        self._declare("orientation_tolerance",   0.05)
        self._declare("scene_wait",              1.0)
        self._declare("cartesian_step",          0.01)
        self._declare("cartesian_fraction",      0.995)
        self._declare("grasp_yaw_offset",        0.0)
        self._declare("tower_x",                 float("nan"))
        self._declare("tower_y",                 float("nan"))

        def _p(name):
            return self.get_parameter(name).value

        self.pose_topic          = _p("pose_topic")
        self.arm_group_name      = _p("arm_group")
        self.hand_group_name     = _p("hand_group")
        self.eef_link            = _p("eef_link")
        self.base_x              = float(_p("robot_base_x"))
        self.base_y              = float(_p("robot_base_y"))
        self.cube_size           = float(_p("cube_size"))
        self.approach_height     = float(_p("approach_height"))
        self.travel_clearance    = float(_p("travel_clearance"))
        self.place_clearance     = float(_p("place_clearance"))
        self.scene_margin        = float(_p("scene_margin"))
        self.tower_candidate_clearance = float(_p("tower_candidate_clearance"))
        self.gripper_open_width  = float(_p("gripper_open_width"))
        self.gripper_speed       = float(_p("gripper_speed"))
        self.gripper_force       = float(_p("gripper_force"))
        self.grasp_epsilon_inner = float(_p("grasp_epsilon_inner"))
        self.grasp_epsilon_outer = float(_p("grasp_epsilon_outer"))
        self.max_planning_time   = float(_p("planning_time"))
        self.max_planning_attempts = int(_p("planning_attempts"))
        self.velocity_scaling    = float(_p("velocity_scaling"))
        self.acceleration_scaling = float(_p("acceleration_scaling"))
        self.position_tolerance  = float(_p("position_tolerance"))
        self.orientation_tolerance = float(_p("orientation_tolerance"))
        self.scene_wait          = float(_p("scene_wait"))
        self.cartesian_step      = float(_p("cartesian_step"))
        self.cartesian_fraction  = float(_p("cartesian_fraction"))
        self.grasp_yaw_offset    = float(_p("grasp_yaw_offset"))
        _tx = float(_p("tower_x"))
        _ty = float(_p("tower_y"))
        self.explicit_tower_x = None if math.isnan(_tx) else _tx
        self.explicit_tower_y = None if math.isnan(_ty) else _ty

        # ── MoveIt2 ──────────────────────────────────────────────────────────
        self.moveit = MoveItPy(node_name="franka_cube_stacker")
        self.arm = self.moveit.get_planning_component(self.arm_group_name)
        self.robot_model = self.moveit.get_robot_model()
        self.planning_frame = self.robot_model.model_frame

        # ── Scene & TF ───────────────────────────────────────────────────────
        self.scene = self.moveit.get_planning_scene_monitor()
        self.managed_names: set = set()
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── Gripper action clients ────────────────────────────────────────────
        self.move_client = None
        self.grasp_client = None
        if _FRANKA_AVAILABLE:
            self.move_client = ActionClient(self, Move, "/franka_gripper/move")
            self.grasp_client = ActionClient(self, Grasp, "/franka_gripper/grasp")

    def _declare(self, name, default):
        try:
            self.declare_parameter(name, default)
        except Exception:
            pass

    # ── Main run loop (identical FSM flow to IRM1) ────────────────────────────

    def run(self) -> None:
        if _FRANKA_AVAILABLE:
            self._wait_for_gripper_servers()

        cubes = self._load_snapshot()
        if not cubes:
            raise RuntimeError("No cubes received from perception node.")

        table_height = min(c.center[2] for c in cubes) - 0.5 * self.cube_size
        tower_xy = self._choose_tower_location(cubes)
        remaining = list(cubes)
        placed: List[CubeState] = []
        tower_yaw: Optional[float] = None

        self.get_logger().info(
            f"Loaded {len(remaining)} cubes. Tower base at "
            f"x={tower_xy[0]:.3f} y={tower_xy[1]:.3f}"
        )

        self._open_gripper()

        while remaining and rclpy.ok():
            cube = self._pick_next_cube(remaining)
            current_top = self._current_tower_top(table_height, len(placed))
            safe_z = self._compute_safe_z(remaining, placed, current_top)

            grasp_yaw = self._choose_grasp_yaw(cube)
            if tower_yaw is None:
                tower_yaw = grasp_yaw

            self._refresh_scene(remaining, placed, table_height, tower_xy)

            pre_grasp = self._make_pose(
                cube.center[0], cube.center[1],
                max(cube.center[2] + self.approach_height, safe_z), grasp_yaw)
            grasp_pose = self._make_pose(
                cube.center[0], cube.center[1], cube.center[2], grasp_yaw)

            self.get_logger().info(
                f"Picking {cube.name} from x={cube.center[0]:.3f} y={cube.center[1]:.3f}")
            self._move_to_pose(pre_grasp, f"pre-grasp for {cube.name}")
            self._execute_vertical_motion(grasp_pose, f"descend to {cube.name}")
            self._grasp_cube()
            self._execute_vertical_motion(pre_grasp, f"lift {cube.name}")

            place_level = len(placed)
            place_z = table_height + 0.5 * self.cube_size + place_level * self.cube_size
            pre_place = self._make_pose(
                tower_xy[0], tower_xy[1],
                max(place_z + self.approach_height, safe_z), tower_yaw)
            place_pose = self._make_pose(
                tower_xy[0], tower_xy[1], place_z + self.place_clearance, tower_yaw)

            self.get_logger().info(f"Placing {cube.name} on tower level {place_level}")
            self._move_to_pose(pre_place, f"pre-place for {cube.name}")
            self._execute_vertical_motion(place_pose, f"place {cube.name}")
            self._open_gripper()
            self._execute_vertical_motion(pre_place, f"retreat after placing {cube.name}")

            cube.center = np.array(
                [tower_xy[0], tower_xy[1], place_z + self.place_clearance], dtype=float)
            cube.yaw = self._normalize_angle(tower_yaw)
            cube.quaternion = self._cube_quaternion(tower_yaw)
            placed.append(cube)
            remaining = [c for c in remaining if c.name != cube.name]

            self.get_logger().info(
                f"{cube.name} placed. {len(remaining)} cubes remaining.")

        self.get_logger().info(f"Tower completed with {len(placed)} cubes.")

    # ── Snapshot loading ──────────────────────────────────────────────────────

    def _load_snapshot(self) -> List[CubeState]:
        """Wait for one PoseArray on the pose topic (replaces rospy.wait_for_message)."""
        self.get_logger().info(f"Waiting for cube poses on {self.pose_topic} ...")
        future_msg = [None]
        event = __import__("threading").Event()

        def _cb(msg):
            future_msg[0] = msg
            event.set()

        sub = self.create_subscription(PoseArray, self.pose_topic, _cb, 1)
        event.wait(timeout=15.0)
        self.destroy_subscription(sub)

        pose_array = future_msg[0]
        if pose_array is None:
            raise RuntimeError(f"Timed out waiting for cube poses on {self.pose_topic}")

        frame_id = pose_array.header.frame_id or self.planning_frame
        cubes: List[CubeState] = []
        for index, pose in enumerate(pose_array.poses):
            transformed = self._transform_pose(pose, frame_id)
            quat = (
                transformed.orientation.x,
                transformed.orientation.y,
                transformed.orientation.z,
                transformed.orientation.w,
            )
            cubes.append(CubeState(
                name=f"cube_{index}",
                center=np.array([
                    transformed.position.x,
                    transformed.position.y,
                    transformed.position.z,
                ], dtype=float),
                quaternion=quat,
                yaw=self._reference_cube_yaw(quat),
                original_index=index,
            ))
        return cubes

    def _transform_pose(self, pose: Pose, source_frame: str) -> Pose:
        if source_frame == self.planning_frame:
            return pose
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                self.planning_frame, source_frame,
                rclpy.time.Time(), Duration(seconds=1))
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException,
                tf2_ros.ConnectivityException) as exc:
            raise RuntimeError(
                f"Could not transform cube poses from {source_frame} to "
                f"{self.planning_frame}: {exc}"
            )

        transform = tf_trans.quaternion_matrix([
            tf_msg.transform.rotation.x, tf_msg.transform.rotation.y,
            tf_msg.transform.rotation.z, tf_msg.transform.rotation.w,
        ])
        transform[0, 3] = tf_msg.transform.translation.x
        transform[1, 3] = tf_msg.transform.translation.y
        transform[2, 3] = tf_msg.transform.translation.z

        pose_matrix = tf_trans.quaternion_matrix([
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w,
        ])
        pose_matrix[0, 3] = pose.position.x
        pose_matrix[1, 3] = pose.position.y
        pose_matrix[2, 3] = pose.position.z

        result = transform @ pose_matrix
        quat = tf_trans.quaternion_from_matrix(result)

        transformed = Pose()
        transformed.position.x = float(result[0, 3])
        transformed.position.y = float(result[1, 3])
        transformed.position.z = float(result[2, 3])
        transformed.orientation.x = float(quat[0])
        transformed.orientation.y = float(quat[1])
        transformed.orientation.z = float(quat[2])
        transformed.orientation.w = float(quat[3])
        return transformed

    # ── MoveIt2 motion planning (moveit_py API) ───────────────────────────────

    def _move_to_pose(self, pose: Pose, description: str) -> None:
        """Plan and execute a pose goal using moveit_py."""
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = self.planning_frame
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        pose_stamped.pose = pose

        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(
            pose_stamped_msg=pose_stamped,
            pose_link=self.eef_link,
        )
        plan_result = self.arm.plan()
        if not plan_result:
            raise RuntimeError(f"MoveIt2 planning failed for: {description}")
        if not self.moveit.execute(plan_result.trajectory, controllers=[]):
            raise RuntimeError(f"MoveIt2 execution failed for: {description}")

    def _execute_vertical_motion(self, target_pose: Pose, description: str) -> None:
        """Attempt Cartesian path; fall back to pose planning on failure."""
        # moveit_py Cartesian path — uses plan_cartesian_path if available,
        # otherwise falls back to standard pose planning.
        try:
            from moveit.core.robot_trajectory import RobotTrajectory
            robot_state = RobotState(self.robot_model)
            robot_state.set_to_current_state()

            pose_stamped = PoseStamped()
            pose_stamped.header.frame_id = self.planning_frame
            pose_stamped.pose = target_pose

            result = self.moveit.plan_cartesian_path(
                robot_state=robot_state,
                link_name=self.eef_link,
                waypoints=[pose_stamped.pose],
                max_step=self.cartesian_step,
                avoid_collisions=True,
            )
            if result and result.fraction >= self.cartesian_fraction:
                self.moveit.execute(result.trajectory, controllers=[])
                return
        except Exception:
            pass

        self.get_logger().warn(
            f"Cartesian path for '{description}' failed or below threshold; "
            "falling back to pose planning."
        )
        self._move_to_pose(target_pose, description)

    # ── Gripper ───────────────────────────────────────────────────────────────

    def _wait_for_gripper_servers(self) -> None:
        if self.move_client and not self.move_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("Timeout waiting for franka_gripper/move action.")
        if self.grasp_client and not self.grasp_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("Timeout waiting for franka_gripper/grasp action.")

    def _open_gripper(self) -> None:
        if not _FRANKA_AVAILABLE or self.move_client is None:
            self.get_logger().warn("Gripper not available — skipping open_gripper")
            return
        goal = Move.Goal()
        goal.width = self.gripper_open_width
        goal.speed = self.gripper_speed
        future = self.move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)

    def _grasp_cube(self) -> None:
        if not _FRANKA_AVAILABLE or self.grasp_client is None:
            self.get_logger().warn("Gripper not available — skipping grasp_cube")
            return
        goal = Grasp.Goal()
        goal.width = self.cube_size
        goal.speed = self.gripper_speed
        goal.force = self.gripper_force
        goal.epsilon.inner = self.grasp_epsilon_inner
        goal.epsilon.outer = self.grasp_epsilon_outer
        future = self.grasp_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)

    # ── Scene management (identical to IRM1 logic) ────────────────────────────

    def _refresh_scene(self, remaining, placed, table_height, tower_xy) -> None:
        with self.scene.read_write() as s:
            s.remove_collision_objects(list(self.managed_names))
            self.managed_names.clear()

            for cube in remaining:
                ps = PoseStamped()
                ps.header.frame_id = self.planning_frame
                ps.pose = self._make_cube_pose(
                    cube.center[0], cube.center[1], cube.center[2], cube.quaternion)
                s.add_box(name=cube.name, pose=ps,
                          size=(self._cube_box_size(),) * 3)
                self.managed_names.add(cube.name)

            for level, cube in enumerate(placed):
                z = (table_height + 0.5 * self.cube_size
                     + level * self.cube_size + self.place_clearance)
                ps = PoseStamped()
                ps.header.frame_id = self.planning_frame
                ps.pose = self._make_cube_pose(
                    tower_xy[0], tower_xy[1], z, cube.quaternion)
                s.add_box(name=cube.name, pose=ps,
                          size=(self._cube_box_size(),) * 3)
                self.managed_names.add(cube.name)

            s.current_state.update()

    def _cube_box_size(self) -> float:
        return self.cube_size + self.scene_margin

    # ── Tower and grasp geometry (unchanged from IRM1) ────────────────────────

    def _choose_tower_location(self, cubes: Sequence[CubeState]) -> np.ndarray:
        if self.explicit_tower_x is not None and self.explicit_tower_y is not None:
            return np.array([self.explicit_tower_x, self.explicit_tower_y], dtype=float)

        candidates = [
            np.array([0.28, -0.24], dtype=float),
            np.array([0.28,  0.24], dtype=float),
            np.array([0.34, -0.20], dtype=float),
            np.array([0.34,  0.20], dtype=float),
            np.array([0.40, -0.18], dtype=float),
            np.array([0.40,  0.18], dtype=float),
        ]
        best_candidate = candidates[0]
        best_score = (-float("inf"), -float("inf"))

        for candidate in candidates:
            min_clearance = min(
                float(np.linalg.norm(candidate - cube.center[:2])) for cube in cubes)
            base_distance = float(
                np.linalg.norm(candidate - np.array([self.base_x, self.base_y])))
            score = (
                1.0 if min_clearance >= self.tower_candidate_clearance else 0.0,
                min_clearance - 0.2 * base_distance,
            )
            if score > best_score:
                best_score = score
                best_candidate = candidate
        return best_candidate

    def _pick_next_cube(self, remaining: Sequence[CubeState]) -> CubeState:
        return max(remaining, key=lambda c: math.hypot(
            c.center[0] - self.base_x, c.center[1] - self.base_y))

    def _current_tower_top(self, table_height: float, placed_count: int) -> float:
        return table_height + placed_count * self.cube_size

    def _compute_safe_z(self, remaining, placed, tower_top: float) -> float:
        max_cube_top = max(c.center[2] + 0.5 * self.cube_size for c in remaining)
        if placed:
            max_cube_top = max(max_cube_top, tower_top + 0.5 * self.cube_size)
        return max_cube_top + self.travel_clearance

    def _choose_grasp_yaw(self, cube: CubeState) -> float:
        current_yaw = self._current_tcp_yaw()
        candidates = self._grasp_yaw_candidates(cube.quaternion)
        return min(candidates,
                   key=lambda y: abs(self._normalize_angle(y - current_yaw)))

    def _current_tcp_yaw(self) -> float:
        with self.scene.read_only() as s:
            state = s.current_state
            state.update_link_transforms()
            tf = state.get_global_link_transform(self.eef_link)
        quat = tf_trans.quaternion_from_matrix(tf)
        _, _, yaw = tf_trans.euler_from_quaternion(quat)
        return yaw

    def _normalize_angle(self, angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))

    def _cube_axes(self, quat):
        return tf_trans.quaternion_matrix(quat)[:3, :3]

    def _cube_horizontal_axes(self, quat):
        vertical = np.array([0.0, 0.0, 1.0])
        rotation = self._cube_axes(quat)
        alignments = [abs(float(np.dot(rotation[:, i], vertical))) for i in range(3)]
        horizontal_indices = sorted(range(3), key=lambda i: alignments[i])[:2]
        projected = []
        for i in horizontal_indices:
            axis = rotation[:, i]
            proj = axis - vertical * float(np.dot(axis, vertical))
            norm = float(np.linalg.norm(proj))
            if norm > 1e-9:
                projected.append(proj / norm)
        return projected

    def _reference_cube_yaw(self, quat) -> float:
        axes = self._cube_horizontal_axes(quat)
        if not axes:
            _, _, yaw = tf_trans.euler_from_quaternion(quat)
            return self._normalize_angle(yaw)
        best = max(axes, key=lambda a: (abs(float(a[0])), abs(float(a[1]))))
        if float(best[0]) < 0.0 or (abs(float(best[0])) < 1e-9 and float(best[1]) < 0.0):
            best = -best
        return self._normalize_angle(math.atan2(float(best[1]), float(best[0])))

    def _grasp_yaw_candidates(self, quat) -> List[float]:
        axes = self._cube_horizontal_axes(quat)
        if not axes:
            ref = self._reference_cube_yaw(quat)
            axes = [np.array([math.cos(ref), math.sin(ref), 0.0])]
        candidates: List[float] = []
        for axis in axes:
            base = math.atan2(float(axis[1]), float(axis[0]))
            for extra in (0.0, math.pi):
                y = self._normalize_angle(base + extra + self.grasp_yaw_offset)
                if not any(abs(self._normalize_angle(y - e)) < 1e-6 for e in candidates):
                    candidates.append(y)
        return candidates

    def _cube_quaternion(self, yaw: float) -> Tuple[float, float, float, float]:
        q = tf_trans.quaternion_from_euler(0.0, 0.0, yaw)
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

    def _gripper_quaternion(self, yaw: float) -> Tuple[float, float, float, float]:
        q = tf_trans.quaternion_from_euler(math.pi, 0.0, yaw)
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

    def _make_pose(self, x, y, z, yaw) -> Pose:
        quat = self._gripper_quaternion(yaw)
        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(z)
        pose.orientation.x = quat[0]
        pose.orientation.y = quat[1]
        pose.orientation.z = quat[2]
        pose.orientation.w = quat[3]
        return pose

    def _make_cube_pose(self, x, y, z, quat) -> Pose:
        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(z)
        pose.orientation.x = quat[0]
        pose.orientation.y = quat[1]
        pose.orientation.z = quat[2]
        pose.orientation.w = quat[3]
        return pose


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FrankaCubeStacker()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        node.get_logger().error(f"franka_cube_stacker failed: {exc}")
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
