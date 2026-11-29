#!/usr/bin/env python3

import json
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Point
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String

from waypoint_navigation.action import NavToWaypoint
from waypoint_navigation.srv import GetWaypoints, PlanStableRoute


class WayPointClient(Node):
    """Run the critical route, switch once, then run the stable route home."""

    CRITICAL_LIMIT = 55.0

    def __init__(self):
        super().__init__("waypoint_client")
        self.action_client = ActionClient(self, NavToWaypoint, "waypoint_navigation")
        self.waypoint_service = self.create_client(GetWaypoints, "waypoints")
        self.stable_service = self.create_client(PlanStableRoute, "plan_stable_route")
        self.goals = []
        self.goal_labels = []
        self.goal_index = 0
        self.goal_handle = None
        self.latest_position = [0.0, 0.0, 13.0]
        self.mission_start_time = None
        self.switch_started = False
        self.critical_saves = 0
        self.critical_targets = set()
        self.pending_critical = True
        self.stable_request_sent = False
        self.mission_complete = False
        self.aborted = False
        self.rth_requested = False
        self.declare_parameter("require_approval", False)
        self.require_approval = bool(self.get_parameter("require_approval").value)
        self.authorized = not self.require_approval
        self.visited_targets = []
        self.status_pub = self.create_publisher(String, "/mission_status", 10)
        self.create_subscription(String, "/operator_command", self.operator_callback, 10)
        self.switch_timer = self.create_timer(0.1, self.check_critical_deadline)

    def _publish_status(self, stage, active_target="STANDBY"):
        msg = String()
        msg.data = json.dumps({
            "stage": stage,
            "active_target": active_target,
            "visited": self.visited_targets,
            "aborted": self.aborted,
        })
        self.status_pub.publish(msg)

    def operator_callback(self, msg):
        try:
            action = json.loads(msg.data).get("action")
        except Exception:
            return
        if action == "authorize" and not self.authorized:
            self.authorized = True
            self.get_logger().info("Operator authorized dispatch")
            if self.goals and not self.aborted:
                self.mission_start_time = time.monotonic()
                self._publish_status("DISPATCH", self.goal_labels[self.goal_index])
                self.send_next_goal()
        elif action == "rth" and not self.rth_requested:
            self.rth_requested = True
            self.aborted = False
            self.pending_critical = False
            self.switch_started = True
            self.get_logger().warn("RTH requested by operator — returning to F6 and exiting")
            self._publish_status("NAVIGATE", "RTH:home:F6")
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
            else:
                self._start_rth_goal()
        elif action == "abort" and not self.aborted:
            self.aborted = True
            self.get_logger().warn("Emergency abort requested by operator")
            self._publish_status("REPORT", "ABORTED")
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()

    def _start_rth_goal(self):
        self.goals = [[0.0, 0.0, 13.0]]
        self.goal_labels = ["home:F6"]
        self.goal_index = 0
        self.send_next_goal()

    def _wait_for_servers(self):
        while rclpy.ok() and not self.action_client.wait_for_server(timeout_sec=1.0):
            self.get_logger().info("Waiting for waypoint action server...")
        while rclpy.ok() and not self.waypoint_service.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for waypoint service...")
        while rclpy.ok() and not self.stable_service.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for stable-route service...")

    def start(self):
        self._wait_for_servers()
        if not rclpy.ok():
            return
        future = self.waypoint_service.call_async(GetWaypoints.Request(get_waypoints=True))
        future.add_done_callback(self.critical_route_callback)

    def _retry_critical_route(self):
        if hasattr(self, 'retry_timer') and self.retry_timer:
            self.retry_timer.cancel()
        future = self.waypoint_service.call_async(GetWaypoints.Request(get_waypoints=True))
        future.add_done_callback(self.critical_route_callback)

    def critical_route_callback(self, future):
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().error(f"Failed to request critical route: {error}")
            return
        if response is None or not response.waypoints.poses:
            self.get_logger().warn("Waypoint route not ready yet (waiting for camera processing). Retrying in 1s...")
            self.retry_timer = self.create_timer(1.0, self._retry_critical_route)
            return
        self.goals = [
            [pose.position.x, pose.position.y, pose.position.z]
            for pose in response.waypoints.poses
        ]
        self.goal_labels = list(response.marker_ids)#[  "transit:E10",      "critical:C10"     
        self.critical_targets = {
            label.removeprefix("critical:") for label in self.goal_labels
            if label.startswith("critical:")
        }
        self.mission_start_time = time.monotonic()
        self.pending_critical = True
        if self.authorized:
            self._publish_status("DISPATCH", self.goal_labels[0] if self.goal_labels else "STANDBY")
            self.send_next_goal()
        else:
            self.get_logger().info("Route ready — waiting for operator authorization on dashboard")
            self._publish_status("AUTHORIZATION", "AWAITING APPROVAL")

    def send_next_goal(self):
        if self.aborted:
            return
        if self.goal_index >= len(self.goals):
            if self.pending_critical:
                self.switch_to_stable()
            return
        waypoint = self.goals[self.goal_index]
        label = self.goal_labels[self.goal_index]
        stage = "OBSERVE" if not label.startswith("transit:") else "NAVIGATE"
        self._publish_status(stage, label)
        goal = NavToWaypoint.Goal()
        goal.waypoint.position.x, goal.waypoint.position.y, goal.waypoint.position.z = waypoint
        goal.hover = not label.startswith("transit:")
        future = self.action_client.send_goal_async(
            goal, feedback_callback=self.feedback_callback
        )
        future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        try:
            handle = future.result()
        except Exception as error:
            self.get_logger().error(f"Waypoint goal failed to start: {error}")
            return
        if not handle.accepted:
            self.get_logger().error("Waypoint goal was rejected")
            return
        self.goal_handle = handle
        result_future = handle.get_result_async()
        result_future.add_done_callback(self.result_callback)

    def result_callback(self, future):
        status = future.result().status
        label = self.goal_labels[self.goal_index]
        self.goal_handle = None
        if status != GoalStatus.STATUS_SUCCEEDED:
            if status == GoalStatus.STATUS_CANCELED and self.rth_requested:
                self._start_rth_goal()
            elif status == GoalStatus.STATUS_CANCELED and self.switch_started:
                self.request_stable_route()
            else:
                self.get_logger().error(
                    f"Goal {label} failed with status {status}"
                )
            return
        if label.startswith("home:"):
            self.mission_complete = True
            self.visited_targets.append(label)
            self._publish_status("REPORT", "LANDED AT F6")
            self.get_logger().info("Mission complete: landed at F6")
            self.destroy_timer(self.switch_timer)
            if self.rth_requested:
                self.get_logger().info("RTH complete — exiting client")
                rclpy.shutdown()
            return
        if not label.startswith("transit:"):
            self.visited_targets.append(label)
        if label.startswith("critical:"):
            self.critical_saves += 1
            if self.critical_saves == len(self.critical_targets):
                self.switch_to_stable()
                return
        self.goal_index += 1
        self.send_next_goal()

    def feedback_callback(self, feedback_message):
        pose = feedback_message.feedback.current_waypoint.pose.position
        self.latest_position = [pose.x, pose.y, pose.z]

    def check_critical_deadline(self):
        if (
            self.pending_critical
            and not self.switch_started
            and self.mission_start_time is not None
            and time.monotonic() - self.mission_start_time >= self.CRITICAL_LIMIT
        ):
            self.switch_to_stable()

    def switch_to_stable(self):
        if self.switch_started:
            return
        self.switch_started = True
        self.pending_critical = False
        if self.goal_handle is not None:
            cancel_future = self.goal_handle.cancel_goal_async()
            cancel_future.add_done_callback(self.cancel_callback)
        else:
            self.request_stable_route()

    def cancel_callback(self, future):
        try:
            response = future.result()
            if not response.goals_canceling:
                self.get_logger().warning("Active goal did not accept cancellation")
        except Exception as error:
            self.get_logger().error(f"Failed to cancel critical goal: {error}")
        self.request_stable_route()

    def request_stable_route(self):
        if self.stable_request_sent:
            return
        self.stable_request_sent = True
        request = PlanStableRoute.Request()
        request.start_position = Point(
            x=float(self.latest_position[0]),
            y=float(self.latest_position[1]),
            z=float(self.latest_position[2]),
        )
        future = self.stable_service.call_async(request)
        future.add_done_callback(self.stable_route_callback)

    def stable_route_callback(self, future):
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().error(f"Failed to request stable route: {error}")
            return
        if response is None or not response.waypoints.poses:
            self.get_logger().error("Stable-route service returned no route")
            return
        self.goals = [
            [pose.position.x, pose.position.y, pose.position.z]
            for pose in response.waypoints.poses
        ]
        self.goal_labels = list(response.marker_ids)
        self.goal_index = 0
        self.send_next_goal()


def main(args=None):
    rclpy.init(args=args)
    node = WayPointClient()
    node.start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down waypoint client")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
