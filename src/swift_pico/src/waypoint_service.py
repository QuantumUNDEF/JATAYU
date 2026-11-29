#!/usr/bin/env python3

import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Pose, PoseArray
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image

from waypoint_navigation.srv import GetWaypoints, PlanStableRoute


class WayPoints(Node):
    """Detect the arena once and provide obstacle-safe mission routes."""

    ARENA_SIZE = 900
    GRID_SIZE = 11
    Z_FLIGHT = 13.0
    F6 = "F6"
    OBSTACLE_CLEARANCE = 0.55

    def __init__(self):
        super().__init__("waypoints_service")
        self.bridge = CvBridge()
        self.route_ready = False
        self.critical_route = []
        self.critical_ids = []
        self.stable_points = {}
        self.obstacle_mask = None
        self.coordinates = self._load_coordinates()

        self.create_service(GetWaypoints, "waypoints", self.waypoint_callback)
        self.create_service(
            PlanStableRoute, "plan_stable_route", self.stable_route_callback
        )
        self.create_subscription(Image, "/image_raw", self.image_callback, 1)

    def _load_coordinates(self):
        path = Path(
            get_package_share_directory("swift_pico")
        ) / "scripts" / "grid_whycode_coordinates.json"
        with path.open(encoding="utf-8") as coordinate_file:
            return json.load(coordinate_file)

    @staticmethod
    def _mask(hsv, low, high):
        return cv2.inRange(hsv, np.array(low), np.array(high))

    def _warp_arena(self, image):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
        try:
            parameters = cv2.aruco.DetectorParameters()
        except AttributeError:
            parameters = cv2.aruco.DetectorParameters_create()

        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(dictionary, parameters)
            corners, ids, _ = detector.detectMarkers(image)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                image, dictionary, parameters=parameters
            )
        if ids is None:
            return None

        target_ids = {80, 85, 90, 95}
        marker_corners = {
            int(marker_id): corner.reshape(4, 2).astype(np.float32)
            for marker_id, corner in zip(ids.flatten(), corners)
            if int(marker_id) in target_ids
        }
        if len(marker_corners) != 4:
            return None

        arena_center = np.mean(
            [np.mean(points, axis=0) for points in marker_corners.values()], axis=0
        )
        inner = [
            points[np.argmin(np.linalg.norm(points - arena_center, axis=1))]
            for points in marker_corners.values()
        ]
        points = np.asarray(inner, dtype=np.float32)
        ordered = np.zeros((4, 2), dtype=np.float32)
        sums = points[:, 0] + points[:, 1]
        differences = points[:, 1] - points[:, 0]
        ordered[0] = points[np.argmin(sums)]
        ordered[1] = points[np.argmin(differences)]
        ordered[2] = points[np.argmax(sums)]
        ordered[3] = points[np.argmax(differences)]
        destination = np.array(
            [[0, 0], [self.ARENA_SIZE - 1, 0],
             [self.ARENA_SIZE - 1, self.ARENA_SIZE - 1], [0, self.ARENA_SIZE - 1]],
            dtype=np.float32,
        )
        transform = cv2.getPerspectiveTransform(ordered, destination)
        return cv2.warpPerspective(
            image, transform, (self.ARENA_SIZE, self.ARENA_SIZE)
        )

    def _grid_id(self, x, y):
        cell = self.ARENA_SIZE / 12.0
        column = max(0, min(10, int(round(x / cell)) - 1))
        row = max(0, min(10, int(round(y / cell)) - 1))
        return f"{chr(65 + column)}{row + 1}"

    def _detect_centres(self, mask):
        kernel = np.ones((5, 5), np.uint8)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        centres = []
        for contour in contours:
            if cv2.contourArea(contour) < 150:
                continue
            moments = cv2.moments(contour)
            if moments["m00"]:
                centres.append(
                    (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
                )
        return centres

    def _detect_obstacles(self, hsv):
        mask = self._mask(hsv, (0, 0, 0), (179, 100, 90))
        mask[:35, :] = 0
        mask[-35:, :] = 0
        # To avoid detecting objects touching the image boundaries.
        mask[:, :35] = 0
        mask[:, -35:] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        obstacles = []
        for contour in contours:
            if cv2.contourArea(contour) < 1000:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            obstacles.append((x, y, width, height))
        return obstacles

    def image_callback(self, message):
        if self.route_ready:
            return
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            arena = self._warp_arena(image)
            if arena is None:
                return
            hsv = cv2.cvtColor(arena, cv2.COLOR_BGR2HSV)
            red = self._mask(hsv, (0, 100, 80), (10, 255, 255))
            red = cv2.bitwise_or(red, self._mask(hsv, (170, 100, 80), (179, 255, 255)))
            yellow = self._mask(hsv, (18, 80, 80), (42, 255, 255))
            red_ids = sorted({self._grid_id(x, y) for x, y in self._detect_centres(red)})
            yellow_ids = sorted({self._grid_id(x, y) for x, y in self._detect_centres(yellow)})
            obstacles = self._detect_obstacles(hsv)
            if len(red_ids) < 3 or len(yellow_ids) < 3:
                return
            self.obstacle_mask = self._build_obstacle_mask(obstacles)
            for marker_id in red_ids + yellow_ids + [self.F6]:
                column = ord(marker_id[0]) - ord("A")
                row = int(marker_id[1:]) - 1
                if 0 <= row < self.GRID_SIZE and 0 <= column < self.GRID_SIZE:
                    self.obstacle_mask[row, column] = False
            self.critical_ids = red_ids[:3]
            self.stable_points = {
                marker_id: self._coordinate(marker_id) for marker_id in yellow_ids[:3]
            }
            critical_points = {
                marker_id: self._coordinate(marker_id) for marker_id in self.critical_ids
            }
            self.critical_route, _ = self._best_route(
                self._coordinate(self.F6), critical_points
            )
            if self.critical_route and self.critical_route[0] == self.F6:
                self.critical_route.pop(0)
            self.route_ready = bool(self.critical_route)
            if self.route_ready:
                self.get_logger().info(
                    f"Detected critical={self.critical_ids}, stable={list(self.stable_points)}"
                )
        except (ValueError, cv2.error) as error:
            self.get_logger().warning(f"Unable to process arena image: {error}")

    def _coordinate(self, marker_id):
        coordinate = self.coordinates[marker_id]
        return (float(coordinate["x"]), float(coordinate["y"]))

    def _build_obstacle_mask(self, obstacles):
        mask = np.zeros((self.GRID_SIZE, self.GRID_SIZE), dtype=bool)
        cell = self.ARENA_SIZE / 12.0
        clearance = self.OBSTACLE_CLEARANCE * cell
        for x, y, width, height in obstacles:
            left, right = x - clearance, x + width + clearance
            top, bottom = y - clearance, y + height + clearance
            for row in range(self.GRID_SIZE):
                for column in range(self.GRID_SIZE):
                    centre_x = (column + 1) * cell
                    centre_y = (row + 1) * cell
                    if left <= centre_x <= right and top <= centre_y <= bottom:
                        mask[row, column] = True
        return mask

    def _node_for_point(self, point):
        distances = [
            (math.dist(point, self._coordinate(marker_id)), marker_id)
            for marker_id in self.coordinates
        ]
        return min(distances)[1]

    def _path(self, start_id, goal_id):
        start = self._node_for_point(self._coordinate(start_id)) if start_id in self.coordinates else start_id
        goal = self._node_for_point(self._coordinate(goal_id))
        open_nodes = [(0.0, start)]
        came_from = {} #we don't need to add start this will help later in  while current in came frome
        cost = {start: 0.0}
        while open_nodes:
            _, current = min(open_nodes)
            open_nodes.remove((_, current))
            if current == goal:
                result = [current]
                while current in came_from:
                    current = came_from[current]
                    result.append(current)
                return list(reversed(result))
            column, row = ord(current[0]) - ord("A"), int(current[1:]) - 1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                next_column, next_row = column + dx, row + dy
                # skip any neighbour that is outside the grid 
                if not (0 <= next_column < self.GRID_SIZE and 0 <= next_row < self.GRID_SIZE):
                    continue
                neighbour = f"{chr(65 + next_column)}{next_row + 1}"
                # skip any neighbour that is blocked by an obstacle
                if self.obstacle_mask is not None and self.obstacle_mask[next_row, next_column]:
                    continue
                new_cost = cost[current] + 1.0
                if new_cost < cost.get(neighbour, float("inf")):
                    cost[neighbour] = new_cost
                    priority = new_cost + math.dist(
                        self._coordinate(neighbour), self._coordinate(goal)
                    )
                    open_nodes.append((priority, neighbour))
                    came_from[neighbour] = current
        return []

    def _best_route(self, start_point, points):
        point_ids = list(points)
        start_id = self._node_for_point(start_point)
        best = None
        for order in itertools.permutations(point_ids):
            route = []
            distance = 0.0
            current = start_id
            for marker_id in order:
                leg = self._path(current, marker_id)
                if not leg:
                    route = []
                    break
                route.extend(leg[1:] if route else leg)
                current = marker_id
            if route:
                compressed = self._compress_route(
                    route,
                    set(points) | {start_id},
                )
                distance = sum(
                    math.dist(self._coordinate(a), self._coordinate(b))
                    for a, b in zip(compressed, compressed[1:])
                )
                route_cost = (distance, len(compressed))
                if best is None or route_cost < best[0]:
                    best = (route_cost, compressed, order)
        if best is None:
            return [], []
        return best[1], best[2]

    def _line_clear(self, start_id, goal_id):
        """Return whether a straight grid segment avoids blocked cells."""
        if self.obstacle_mask is None:
            return True
        x0, y0 = ord(start_id[0]) - ord("A"), int(start_id[1:]) - 1
        x1, y1 = ord(goal_id[0]) - ord("A"), int(goal_id[1:]) - 1
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        step_x = 1 if x1 >= x0 else -1
        step_y = 1 if y1 >= y0 else -1
        error = dx - dy
        x, y = x0, y0
        previous = (x, y)

        while True:
            if self.obstacle_mask[y, x]:# NumPy uses [row, column], so the order is [y, x], not [x, y].
                return False
            if (x, y) == (x1, y1):
                return True
            double_error = 2 * error
            if double_error > -dy:
                error -= dy
                x += step_x
            if double_error < dx:
                error += dx
                y += step_y
            if x != previous[0] and y != previous[1]:
                if self.obstacle_mask[previous[1], x]:
                    return False
                if self.obstacle_mask[y, previous[0]]:
                    return False
            previous = (x, y)

    def _compress_route(self, route, required):
        if len(route) < 3:
            return route
        compressed = [route[0]]
        segment_start = 0
        required = set(required)

        for segment_end in range(1, len(route)):
            if route[segment_end] not in required and segment_end != len(route) - 1: #defensive check so the route never loses its endpoint.
                continue
            cursor = segment_start
            while cursor < segment_end:
                next_cursor = segment_end
                while (
                    next_cursor > cursor + 1
                    and not self._line_clear(route[cursor], route[next_cursor])
                ):
                    next_cursor -= 1
                compressed.append(route[next_cursor])
                cursor = next_cursor
            segment_start = segment_end
        return compressed

    def _pose_array(self, route):
        poses = PoseArray()
        poses.header.stamp = self.get_clock().now().to_msg()
        poses.header.frame_id = "whycon"
        for marker_id in route:
            pose = Pose()
            pose.position.x, pose.position.y = self._coordinate(marker_id)
            pose.position.z = self.Z_FLIGHT
            poses.poses.append(pose)
        return poses

    def waypoint_callback(self, request, response):
        if not request.get_waypoints:
            return response
        if not self.route_ready:
            self.get_logger().warning("Critical route requested before image processing")
            return response
        response.waypoints = self._pose_array(self.critical_route)
        response.marker_ids = [
            f"critical:{marker_id}" if marker_id in self.critical_ids
            else f"transit:{marker_id}"
            for marker_id in self.critical_route
        ]
        return response

    def stable_route_callback(self, request, response):
        if not self.route_ready or len(self.stable_points) < 3:
            self.get_logger().warning("Stable route requested before image processing")
            return response
        start = (request.start_position.x, request.start_position.y)
        start_id = self._node_for_point(start)
        route, _ = self._best_route(start, self.stable_points)
        complete = list(route)
        if complete and complete[0] == start_id:
            complete.pop(0)
        current = complete[-1] if complete else start_id
        home_leg = self._path(current, self.F6)
        complete.extend(home_leg[1:] if complete else home_leg)
        complete = self._compress_route(
            complete,
            set(self.stable_points) | {self.F6},
        )
        response.waypoints = self._pose_array(complete)
        response.marker_ids = [
            f"home:{marker_id}" if index == len(complete) - 1 and marker_id == self.F6
            else f"stable:{marker_id}" if marker_id in self.stable_points
            else f"transit:{marker_id}"
            for index, marker_id in enumerate(complete)
        ]
        return response


def main():
    rclpy.init()
    node = WayPoints()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
