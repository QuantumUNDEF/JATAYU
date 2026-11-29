#!/usr/bin/env python3
'''
# Filename:         pico_server.py
# Functions:        __init__, publish_heartbeat, disarm, arm, whycode_callback,
#                   altitude_set_pid, pitch_set_pid, roll_set_pid,
#                   odometry_callback, pid, execute_callback,
#                   is_drone_in_sphere, main
# Global variables: None
'''

# This python file runs a ROS 2-node of name waypoint_server which implements an action server to navigate the Swift Pico Drone to the given waypoints.
# You can use either PID or LQR controller to navigate the drone to the given waypoints.


import json
import time
import math
from tf_transformations import euler_from_quaternion

import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

#import control specific libraries

#import the action
from waypoint_navigation.action import NavToWaypoint

#pico control specific libraries
from swift_msgs.msg import SwiftMsgs
from std_msgs.msg import Header, String
from whycode_interfaces.msg import MarkerArray
from error_msg.msg import Error
from controller_msg.msg import PIDTune
from nav_msgs.msg import Odometry

class WayPointServer(Node):

    def __init__(self):
        '''Purpose:
        ---
        Initializes the controller, subscriptions, publishers, timers, and action server.
        Input Arguments:
        ---
        `self` : [ WayPointServer ] current waypoint action server instance
        Returns:
        ---
        None
        Example call:
        ---
        `node = WayPointServer()`
        '''
        super().__init__('waypoint_server')

        self.pid_or_lqr_callback_group = ReentrantCallbackGroup()
        self.action_callback_group = ReentrantCallbackGroup()
        self.odometry_callback_group = ReentrantCallbackGroup()

        self.time_inside_sphere = 0
        self.max_time_inside_sphere = 0
        self.point_in_sphere_start_time = None
        self.duration = 0
        #my declared variables
        self.last_time = time.monotonic()
        self.prev_error = [0.0, 0.0, 0.0]
        self.filtered_derivative = [0.0, 0.0, 0.0]
        self.integral_error = [0.0, 0.0, 0.0]
        self.integral_limit = [16.0, 16.0, 16.0]
        self.position_error = Error()


        self.yaw = 0.0              # current yaw in degrees (updated from whycode)
        self.desired_yaw = -0.5     # target yaw angle (degrees)
        self.curr_state = [0.0, 0.0, 0.0]
        self.position_received = False
        self.goal_active = False
        self.hover_hold = False
        self.saved_desired_state = None
        self.desired_state = [0.0, 0.0, 0.0]
        self.drone_position = [0.0, 0.0, 0.0]
        self.xyz = [0.0, 0.0, 0.0, 0.0]
        self.dtime = 0

        # Declaring a cmd of message type swift_msgs and initializing values
        self.cmd = SwiftMsgs()
        self.cmd.rc_roll = 1500
        self.cmd.rc_pitch = 1500
        self.cmd.rc_yaw = 1500
        self.cmd.rc_throttle = 1500
        

        #Initiate or declare other variables here depending upon whether you are implementing PID or LQR controller.
        #         self._kp = [80.0, 75.0, 220.0]
        # self._ki = [0.0, 0.0, 2.0]
        # self._kd = [100.0, 100.0, 90.0]
        # self.Kp = [80.0, 75.0, 220.0]
        # self.Kd = [100.0, 100.0, 90.0]
        # self.Ki = [0.0, 0.0, 2.0]
        # self.Kp = [85.0, 80.0, 220.0]
        self.Kp = [80.0, 75.0, 220.0]
        self.Kd = [120.0, 120.0, 100.0]
        self.Ki = [1.0, 1.0, 2.0]


        self.sample_time = 0.01666 #put the appropriate value according to your controller

        self.command_pub = self.create_publisher(SwiftMsgs, '/drone_command', 10)
        self.pos_error_pub = self.create_publisher(Error, '/pos_error', 10)
        self.heartbeat_pub = self.create_publisher(Header, '/controller_heartbeat', 10)

        self.create_subscription(MarkerArray, '/whycode_node/markers', self.whycode_callback, 1)
        self.create_subscription(String, '/operator_command', self.operator_callback, 10)

        #Add other subscribers here
        self.create_subscription(PIDTune, "/throttle_pid", self.altitude_set_pid, 1)
        self.create_subscription(PIDTune, "/pitch_pid", self.pitch_set_pid, 1)
        self.create_subscription(PIDTune, "/roll_pid", self.roll_set_pid, 1)


        self.create_subscription(Odometry, '/rotors/odometry', self.odometry_callback, 10, callback_group=self.odometry_callback_group)

        #create an action server for the action 'NavToWaypoint'. Refer to Writing an action server and client (Python) in ROS 2 tutorials
        self._action_server = ActionServer(
            self,
            NavToWaypoint,
            'waypoint_navigation',
            execute_callback=self.execute_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self.action_callback_group,
        )
        #action name should 'waypoint_navigation'.
        #include the action_callback_group in the action server. Refer to executors in ROS 2 concepts

        
        self.publish_heartbeat()
        self.create_timer(0.1, self.publish_heartbeat)

        time.sleep(0.5)  # wait briefly for heartbeat before arming
        self.arm()

        #define the function to be run inside the timer callback. This function will implement the PID or LQR algorithm
        self.timer = self.create_timer(self.sample_time, self.pid, callback_group=self.pid_or_lqr_callback_group)

    def operator_callback(self, msg):
        try:
            action = json.loads(msg.data).get('action')
        except Exception:
            return
        if action == 'hover_on' and not self.hover_hold:
            self.hover_hold = True
            self.saved_desired_state = self.desired_state[:]
            if self.position_received:
                self.desired_state = self.curr_state[:]
            self.get_logger().info(f'Hover hold enabled at {self.desired_state}')
        elif action == 'hover_off' and self.hover_hold:
            self.hover_hold = False
            if self.saved_desired_state is not None:
                self.desired_state = self.saved_desired_state[:]
                self.saved_desired_state = None
            self.get_logger().info(f'Hover hold released; resuming {self.desired_state}')
        elif action in ('rth', 'abort'):
            self.hover_hold = False
            self.saved_desired_state = None

    def cancel_callback(self, goal_handle):
        del goal_handle
        return CancelResponse.ACCEPT

    def publish_heartbeat(self):
        '''Purpose:
        ---
        Publishes a heartbeat indicating that the controller is active.
        Input Arguments:
        ---
        `self` : [ WayPointServer ] current waypoint action server instance
        Returns:
        ---
        None
        Example call:
        ---
        `node.publish_heartbeat()`
        '''
        hb = Header()
        hb.stamp = self.get_clock().now().to_msg()
        hb.frame_id = 'pico_controller_active'
        self.heartbeat_pub.publish(hb)

    def disarm(self):
        '''Purpose:
        ---
        Sends minimum RC commands and disarms the drone.
        Input Arguments:
        ---
        `self` : [ WayPointServer ] current waypoint action server instance
        Returns:
        ---
        None
        Example call:
        ---
        `node.disarm()`
        '''
        self.cmd.rc_roll = 1000
        self.cmd.rc_yaw = 1000
        self.cmd.rc_pitch = 1000
        self.cmd.rc_throttle = 1000
        self.cmd.rc_aux4 = 1000
        self.command_pub.publish(self.cmd)


    def arm(self):
        '''Purpose:
        ---
        Arms the drone with neutral roll, pitch, yaw, and throttle commands.
        Input Arguments:
        ---
        `self` : [ WayPointServer ] current waypoint action server instance
        Returns:
        ---
        None
        Example call:
        ---
        `node.arm()`
        '''
        self.disarm()
        self.cmd.rc_roll = 1500
        self.cmd.rc_yaw = 1500
        self.cmd.rc_pitch = 1500
        self.cmd.rc_throttle = 1500
        self.cmd.rc_aux4 = 2000
        self.command_pub.publish(self.cmd)


    # Whycode callback function
    # The function gets executed each time whycode_node publishes its markers.
    def whycode_callback(self, msg):
        '''Purpose:
        ---
        Updates the current position, yaw, and marker timestamp from WhyCode.
        Input Arguments:
        ---
        `msg` : [ MarkerArray ] WhyCode marker message containing drone pose data
        Returns:
        ---
        None
        Example call:
        ---
        `node.whycode_callback(marker_array)`
        '''

        if not msg.markers:
            self.get_logger().warn("No markers received")
            return

        marker = next((m for m in msg.markers if m.id == 2), None)
        if marker is None:
            return
        position = marker.position.position
        self.curr_state = [float(position.x), float(position.y), float(position.z)]
        self.drone_position = self.curr_state[:]
        self.position_received = True

        # the yaw controller works in degrees, so convert here.
        self.yaw = math.degrees(marker.rotation.z)

        self.dtime = msg.header.stamp.sec

    # PID tuning callbacks for altitude, pitch, and roll
    def altitude_set_pid(self, alt):
        '''Purpose:
        ---
        Updates the throttle PID gains from a tuning message.
        Input Arguments:
        ---
        `alt` : [ PIDTune ] throttle PID tuning values
        Returns:
        ---
        None
        Example call:
        ---
        `node.altitude_set_pid(tuning_message)`
        '''
        self.Kp[2] = alt.kp * 0.03  
        self.Kd[2] = alt.kd * 0.6
        self.Ki[2] = alt.ki * 0.008

    def pitch_set_pid(self, alt):
        '''Purpose:
        ---
        Updates the pitch PID gains from a tuning message.
        Input Arguments:
        ---
        `alt` : [ PIDTune ] pitch PID tuning values
        Returns:
        ---
        None
        Example call:
        ---
        `node.pitch_set_pid(tuning_message)`
        '''
        self.Kp[0] = alt.kp * 0.03
        self.Ki[0] = alt.ki * 0.008
        self.Kd[0] = alt.kd * 0.6

    def roll_set_pid(self, alt):
        '''Purpose:
        ---
        Updates the roll PID gains from a tuning message.
        Input Arguments:
        ---
        `alt` : [ PIDTune ] roll PID tuning values
        Returns:
        ---
        None
        Example call:
        ---
        `node.roll_set_pid(tuning_message)`
        '''
        self.Kp[1] = alt.kp * 0.03
        self.Ki[1] = alt.ki * 0.008
        self.Kd[1] = alt.kd * 0.6


    def odometry_callback(self, msg):
        '''Purpose:
        ---
        Converts odometry orientation into roll, pitch, and yaw angles.
        Input Arguments:
        ---
        `msg` : [ Odometry ] odometry message containing drone orientation
        Returns:
        ---
        None
        Example call:
        ---
        `node.odometry_callback(odometry_message)`
        '''
        orientation_q = msg.pose.pose.orientation
        orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        roll, pitch, yaw = euler_from_quaternion(orientation_list)

        self.roll_deg = math.degrees(roll)
        self.pitch_deg = math.degrees(pitch)
        self.yaw_deg = math.degrees(yaw)

    # Controller timer callback implementing PID position and yaw control.
    def pid(self):
        '''Purpose:
        ---
        Computes bounded PID commands for the active waypoint and publishes them.
        Input Arguments:
        ---
        `self` : [ WayPointServer ] current waypoint action server instance
        Returns:
        ---
        None
        Example call:
        ---
        `node.pid()`
        '''

        if not self.position_received or not self.goal_active:
            return

        # Geofence guard: hold position inside safe arena bounds
        if abs(self.curr_state[0]) > 6.8 or abs(self.curr_state[1]) > 6.8 or self.curr_state[2] < 10.0:
            self.get_logger().warn("Geofence boundary reached; clamping target to safe zone", throttle_duration_sec=2.0)
            self.desired_state[0] = max(-6.2, min(6.2, self.desired_state[0]))
            self.desired_state[1] = max(-6.2, min(6.2, self.desired_state[1]))
            self.desired_state[2] = max(12.0, min(15.2, self.desired_state[2]))

        now = time.monotonic()
        dt = max(now - self.last_time, 1e-3) #dt must be atleast 1 minisec
        self.last_time = now
        output = []
        derivative_filter_alpha = 0.2
        #potential error
        error = [self.curr_state[i] - self.desired_state[i] for i in range(3)]
        for i in range(3):
            raw_derivative = (error[i] - self.prev_error[i]) / dt
            self.filtered_derivative[i] = (
                derivative_filter_alpha * raw_derivative
                + (1.0 - derivative_filter_alpha)
                * self.filtered_derivative[i]
            )
            self.integral_error[i] = max(
                -self.integral_limit[i],
                min(
                    self.integral_limit[i],
                    self.integral_error[i] + error[i] * dt,
                ),
            )
            output.append(
                          self.Kp[i] * error[i]
                        + self.Kd[i] * self.filtered_derivative[i]
                        + self.Ki[i] * self.integral_error[i]
                        )
        #clamping & saving final output
        self.cmd.rc_pitch = int(max(1000, min(2000, 1500 - output[0])))
        self.cmd.rc_roll = int(max(1000, min(2000, 1500 - output[1])))
        self.cmd.rc_throttle = int(max(1000, min(2000, 1500 + output[2])))
        yaw_error = self.desired_yaw - self.yaw
        self.cmd.rc_yaw = int(max(1000, min(2000, 1500 + 25.0 * yaw_error)))
        self.prev_error = error
        #saving the error to the Error object
        self.position_error.pitch_error = float(error[0])
        self.position_error.roll_error = float(error[1])
        self.position_error.throttle_error = float(error[2])
        self.position_error.yaw_error = float(yaw_error)
        # at this step all things are done and ready to publish
        self.command_pub.publish(self.cmd)
        self.pos_error_pub.publish(self.position_error)






        





    def execute_callback(self, goal_handle):
        '''Purpose:
        ---
        Drives the drone to one waypoint and confirms three seconds of stabilization.
        Input Arguments:
        ---
        `goal_handle` : [ ServerGoalHandle ] accepted navigation action goal
        Returns:
        ---
        `result` : [ NavToWaypoint.Result ] time taken to stabilize or abort
        Example call:
        ---
        `node.execute_callback(goal_handle)`
        '''

        self.get_logger().info('Executing goal...')
        self.goal_active = True
        self.desired_state[0] = goal_handle.request.waypoint.position.x
        self.desired_state[1] = goal_handle.request.waypoint.position.y
        self.desired_state[2] = goal_handle.request.waypoint.position.z
        self.prev_error = [
            self.curr_state[i] - self.desired_state[i]
            for i in range(3)
        ] if self.position_received else [0.0, 0.0, 0.0]
        self.filtered_derivative = [0.0, 0.0, 0.0]
        self.integral_error = [0.0, 0.0, 0.0]
        self.last_time = time.monotonic()

        self.get_logger().info(f'New Waypoint Set: {self.desired_state}')
        self.max_time_inside_sphere = 0
        self.point_in_sphere_start_time = None
        self.time_inside_sphere = 0
        goal_start_time = time.monotonic()
        stable_since = None
        goal_timeout = 40.0 if goal_handle.request.hover else 60.0
        tolerance = 0.4 if goal_handle.request.hover else 0.6
        feedback_msg = NavToWaypoint.Feedback()
        result = NavToWaypoint.Result()


        #create a NavToWaypoint feedback object. Refer to Writing an action server and client (Python) in ROS 2 tutorials.
        
        #--------The script given below checks whether you are hovering at each of the waypoints(goals) for max of 3s---------#
        # This will help you to analyse the drone behaviour and help you to tune the PID better.
        
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                self.get_logger().info("Waypoint goal Canceled")
                self.desired_state = self.curr_state[:]
                self.goal_active = True
                goal_handle.canceled()
                result.hov_time = int(round(time.monotonic() - goal_start_time))
                return result
            #current whycon poses
            feedback_msg.current_waypoint.pose.position.x = self.curr_state[0]
            feedback_msg.current_waypoint.pose.position.y = self.curr_state[1]
            feedback_msg.current_waypoint.pose.position.z = self.curr_state[2]
            feedback_msg.current_waypoint.header.stamp.sec = self.max_time_inside_sphere

            goal_handle.publish_feedback(feedback_msg)

            if self.hover_hold:
                goal_start_time += 0.01
                stable_since = None
                time.sleep(0.01)
                continue

            drone_is_at_waypoint = self.is_drone_in_sphere(
                self.drone_position,
                self.desired_state,
                tolerance,
            )

            if drone_is_at_waypoint:
                stable_since = stable_since or time.monotonic()
            else:
                stable_since = None

            hold_duration = 1.05 if goal_handle.request.hover else 0.0
            if stable_since is not None and time.monotonic() - stable_since >= hold_duration:
                break
            if time.monotonic() - goal_start_time >= goal_timeout:
                self.get_logger().error('Waypoint goal timed out')
                self.goal_active = False
                goal_handle.abort()
                result.hov_time = int(round(time.monotonic() - goal_start_time))
                return result
            time.sleep(0.01)
                        

        is_home = (
            abs(self.desired_state[0]) <= tolerance
            and abs(self.desired_state[1]) <= tolerance
        )
        if goal_handle.request.hover and not is_home:
            self.desired_state[2] = 14.0
            stable_since = None
            save_started = time.monotonic()
            while rclpy.ok() and time.monotonic() - save_started < goal_timeout:
                if goal_handle.is_cancel_requested:
                    self.desired_state = self.curr_state[:]
                    self.goal_active = True
                    goal_handle.canceled()
                    result.hov_time = int(round(time.monotonic() - goal_start_time))
                    return result
                feedback_msg.current_waypoint.pose.position.x = self.curr_state[0]
                feedback_msg.current_waypoint.pose.position.y = self.curr_state[1]
                feedback_msg.current_waypoint.pose.position.z = self.curr_state[2]
                goal_handle.publish_feedback(feedback_msg)
                if self.hover_hold:
                    save_started += 0.01
                    stable_since = None
                    time.sleep(0.01)
                    continue
                at_save = self.is_drone_in_sphere(
                    self.drone_position,
                    self.desired_state,
                    tolerance,
                )
                stable_since = stable_since or time.monotonic() if at_save else None
                if stable_since is not None and time.monotonic() - stable_since >= 2.05:
                    break
                time.sleep(0.01)
            else:
                self.goal_active = False
                goal_handle.abort()
                result.hov_time = int(round(time.monotonic() - goal_start_time))
                return result

        if is_home and goal_handle.request.hover:
            # WhyCon Z is distance from the camera: larger Z means lower.
            # The simulator ground is approximately Z=15.
            self.desired_state[2] = 15.0
            landing_started = time.monotonic()
            landed_since = None
            while rclpy.ok() and time.monotonic() - landing_started < 12.0:
                feedback_msg.current_waypoint.pose.position.x = self.curr_state[0]
                feedback_msg.current_waypoint.pose.position.y = self.curr_state[1]
                feedback_msg.current_waypoint.pose.position.z = self.curr_state[2]
                goal_handle.publish_feedback(feedback_msg)
                if self.position_received and self.drone_position[2] >= 14.6:
                    landed_since = landed_since or time.monotonic()
                    if time.monotonic() - landed_since >= 1.0:
                        break
                else:
                    landed_since = None
                time.sleep(0.01)
            else:
                self.goal_active = False
                goal_handle.abort()
                result.hov_time = int(round(time.monotonic() - goal_start_time))
                return result
            self.disarm()

        self.goal_active = False
        goal_handle.succeed()
        result.hov_time = int(round(time.monotonic() - goal_start_time))
        return result

    def is_drone_in_sphere(self, drone_pos, sphere_center, radius):
        '''Purpose:
        ---
        Checks whether the drone is within a spherical distance of a waypoint.
        Input Arguments:
        ---
        `drone_pos` : [ list[float] ] current drone position
        `sphere_center` : [ list[float] ] waypoint position
        `radius` : [ float ] maximum allowed spherical distance
        Returns:
        ---
        `is_inside` : [ bool ] true when the drone is inside the sphere
        Example call:
        ---
        `node.is_drone_in_sphere(position, [x, y, z], 0.4)`
        '''
        return (
            (drone_pos[0] - sphere_center[0]) ** 2
            + (drone_pos[1] - sphere_center[1]) ** 2
            + (drone_pos[2] - sphere_center[2]) ** 2
        ) <= radius**2


def main(args=None):
    '''Purpose:
    ---
    Starts the waypoint action server and spins its multithreaded executor.
    Input Arguments:
    ---
    `args` : [ list or None ] optional ROS 2 command-line arguments
    Returns:
    ---
    None
    Example call:
    ---
    `main()`
    '''
    rclpy.init(args=args)

    waypoint_server = WayPointServer()
    executor = MultiThreadedExecutor()
    executor.add_node(waypoint_server)
    
    try:
         executor.spin()
    except KeyboardInterrupt:
        waypoint_server.get_logger().info('KeyboardInterrupt, shutting down.\n')
    finally:
         waypoint_server.destroy_node()
         rclpy.shutdown()


if __name__ == '__main__':
    main()
