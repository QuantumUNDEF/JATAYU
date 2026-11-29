#!/usr/bin/env python3
'''
# Filename:         pico_controller_PID.py
# Functions:        __init__, publish_heartbeat, disarm, arm,
#                   whycode_callback, altitude_set_pid, pitch_set_pid,
#                   roll_set_pid, pid, main
# Global variables: None
'''

'''
This python file runs a ROS 2-node of name pico_control which holds the position of Swift Pico Drone on the given drone.

This node publishes and subsribes the following topics:

        PUBLICATIONS            SUBSCRIPTIONS
        /drone_command          /whycode_node/markers
        /pos_error              /throttle_pid
                                /pitch_pid
                                /roll_pid

Rather than using different variables, use list. eg : self.desired_state = [1,2,3], where index corresponds to x,y,z ...rather than defining self.x_desired_state = 1, self.y_desired_state = 2

CODE MODULARITY AND TECHNIQUES MENTIONED LIKE THIS WILL HELP YOU GAINING MORE MARKS WHILE CODE EVALUATION.
'''

# Importing the required libraries

from swift_msgs.msg import SwiftMsgs
from whycode_interfaces.msg import MarkerArray
from controller_msg.msg import PIDTune
from error_msg.msg import Error
from std_msgs.msg import Header

import time
import rclpy
from rclpy.node import Node


class Swift_Pico(Node):

    def __init__(self):
        '''Purpose:
        ---
        Creates the PID controller node, publishers, and subscribers.
        Input Arguments:
        ---
        `self` : [ Swift_Pico ] current controller node instance
        Returns:
        ---
        None
        Example call:
        ---
        `node = Swift_Pico()`
        '''
        super().__init__('pico_controller')  # initializing ros node with name pico_controller

        # This corresponds to your current position of drone. This value must be updated in your whycode callback
        # [x,y,z]
        self.position_received = False
        self.current_state = [0.0, 0.0, 0.0]

        # This corresponds to the setpoint you want the drone to reach or hold
        # [x_desired_state, y_desired_state, z_desired_state]
        self.desired_state = [1.5, -1.5, 13.0]  # whycode marker at the position of the drone given in the scene. Make the whycode marker associated with position_to_hold drone renderable and make changes accordingly

        # Declaring a cmd of message type swift_msgs and initializing values
        self.cmd = SwiftMsgs()
        self.cmd.rc_roll = 1500
        self.cmd.rc_pitch = 1500
        self.cmd.rc_yaw = 1500
        self.cmd.rc_throttle = 1500
        self.cmd.rc_aux4 = 1000

        #initial setting of Kp, Kd and ki for [roll, pitch, throttle]. eg: self.Kp[2] corresponds to Kp value in throttle axis
        #after tuning and computing corresponding PID parameters, change the parameters
        #We will go with  Kp, Kd and ki for [pitch,roll throttle]
        #self.Kp = [210.030, 240.030, 1953.120]
        #self.Ki = [0.0, 0.0, 38.256]
        #self.Kd = [29.400, 120.000, 126.600]
        # self.Kp = [110, 100.0, 300.0]
        # self.Ki = [0.0, 0.0, 0.0]
        # self.Kd = [80.0, 80.0, 90.0]
        self.Kp = [95.0, 90.0, 270.0]
        self.Ki = [0.0, 0.0, 0.0]
        self.Kd = [65.0, 65.0, 85.0]

        #-----------------------Add other required variables for pid here ----------------------------------------------
        self.max_values = [2000, 2000, 2000]
        self.min_values = [1000, 1000, 1000]
        self.prev_error = [0.0, 0.0, 0.0]
        self.error_sum = [0.0, 0.0, 0.0]
        self.error = [0.0, 0.0, 0.0]
        self.output = [0.0, 0.0, 0.0]
        self.pos_error = Error()

        #pitch, roll , throttle

        # Hint : Add variables for storing previous errors in each axis, like self.prev_error = [0,0,0] where corresponds to [pitch, roll, throttle]        #        Add variables for limiting the values like self.max_values = [2000,2000,2000] corresponding to [roll, pitch, throttle]
        #                                                   self.min_values = [1000,1000,1000] corresponding to [pitch, roll, throttle]
        #                                                                   You can change the upper limit and lower limit accordingly.
        #----------------------------------------------------------------------------------------------------------

        # # This is the sample time in which you need to run pid. Choose any time which you seem fit.
        self.sample_time = 0.033  # in seconds
        self.last_time = self.get_clock().now()

        # Publishing /drone_command, /pos_error
        self.command_pub = self.create_publisher(SwiftMsgs, '/drone_command', 10)
        self.pos_error_pub = self.create_publisher(Error, '/pos_error', 10)
        self.heartbeat_pub = self.create_publisher(Header, '/controller_heartbeat', 10)

        #------------------------Add other ROS 2 Publishers here-----------------------------------------------------

        # Subscribing to /whycode_node/markers, /throttle_pid, /pitch_pid, roll_pid
        self.create_subscription(MarkerArray, '/whycode_node/markers', self.whycode_callback, 1)
        self.create_subscription(PIDTune, "/throttle_pid", self.altitude_set_pid, 1)
        self.create_subscription(PIDTune, "/pitch_pid", self.pitch_set_pid, 1)
        self.create_subscription(PIDTune, "/roll_pid", self.roll_set_pid, 1)

        #------------------------Add other ROS Subscribers here-----------------------------------------------------

        self.publish_heartbeat()
        self.create_timer(0.1, self.publish_heartbeat)
        self.create_timer(self.sample_time, self.pid)

        # self.create_timer(0.1, self.publish_heartbeat)

        time.sleep(0.5)  # wait briefly for heartbeat before arming
        self.arm()  # ARMING THE DRONE

        # Creating a timer to run the pid function periodically, refer ROS 2 tutorials on how to create a publisher subscriber(Python)

    def publish_heartbeat(self):
        '''Purpose:
        ---
        Publishes a heartbeat showing that the PID controller is active.
        Input Arguments:
        ---
        `self` : [ Swift_Pico ] current controller node instance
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
        Sends minimum RC values to disarm the drone.
        Input Arguments:
        ---
        `self` : [ Swift_Pico ] current controller node instance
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
        Arms the drone with neutral flight commands.
        Input Arguments:
        ---
        `self` : [ Swift_Pico ] current controller node instance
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
        self.command_pub.publish(self.cmd)  # Publishing /drone_command

    # Whycode callback function
    # The function gets executed each time when /whycode_node publishes /whycode_node/markers
    def whycode_callback(self, msg):
        '''Purpose:
        ---
        Updates the current drone position from WhyCode markers.
        Input Arguments:
        ---
        `msg` : [ MarkerArray ] latest WhyCode marker message
        Returns:
        ---
        None
        Example call:
        ---
        `node.whycode_callback(marker_message)`
        '''
        if not msg.markers:
            return

        self.current_state[0] = float(msg.markers[0].position.position.x)
        self.current_state[1] = float(msg.markers[0].position.position.y)
        self.current_state[2] = float(msg.markers[0].position.position.z)
        self.position_received = True

        #--------------------Set the remaining co-ordinates of the drone from msg----------------------------------------------
        #---------------------------------------------------------------------------------------------------------------

    # Callback function for /throttle_pid
    # This function gets executed each time when /drone_pid_tuner publishes /throttle_pid
    def altitude_set_pid(self, alt):
        '''Purpose:
        ---
        Updates throttle PID gains from tuner input.
        Input Arguments:
        ---
        `alt` : [ PIDTune ] throttle tuning values
        Returns:
        ---
        None
        Example call:
        ---
        `node.altitude_set_pid(tuning_message)`
        '''
        self.Kp[2] = alt.kp * 0.03  # This is just for an example. You can change the ratio/fraction value accordingly
        self.Kd[2] = alt.kd * 0.6
        self.Ki[2] = alt.ki * 0.008

    def pitch_set_pid(self, alt):
        '''Purpose:
        ---
        Updates pitch PID gains from tuner input.
        Input Arguments:
        ---
        `alt` : [ PIDTune ] pitch tuning values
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
        Updates roll PID gains from tuner input.
        Input Arguments:
        ---
        `alt` : [ PIDTune ] roll tuning values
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

    #----------------------------Define callback function like altitide_set_pid to tune pitch, roll--------------
    #----------------------------------------------------------------------------------------------------------------------

    def pid(self):
        '''Purpose:
        ---
        Calculates and publishes bounded PID commands for all three axes.
        Input Arguments:
        ---
        `self` : [ Swift_Pico ] current controller node instance
        Returns:
        ---
        None
        Example call:
        ---
        `node.pid()`
        '''
        #-----------------------------Write the PID algorithm here--------------------------------------------------------------

        # Steps:
        #   1. Compute error in each axis. eg: error[0] = self.current_state[0] - self.desired_state[0] ,where error[0] corresponds to error in x...
        #   2. Compute the error (for proportional), change in error (for derivative) and sum of errors (for integral) in each axis. Refer "Understanding PID.pdf" to understand PID equation.
        #   3. Calculate the pid output required for each axis. For eg: calcuate self.out_roll, self.out_pitch, etc.
        #   4. Reduce or add this computed output value on the avg value ie 1500. For eg: self.cmd.rcRoll = 1500 + self.out_roll. LOOK OUT FOR SIGN (+ or -). EXPERIMENT AND FIND THE CORRECT SIGN
        #   5. Don't run the pid continously. Run the pid only at the a sample time. self.sampletime defined above is for this purpose. THIS IS VERY IMPORTANT.
        #   6. Limit the output value and the final command value between the maximum(2000) and minimum(1000)range before publishing. For eg : if self.cmd.rcPitch > self.max_values[1]:
        #                                                                                                                       self.cmd.rcPitch = self.max_values[1]
        #   7. Update previous errors.eg: self.prev_error[1] = error[1] where index 1 corresponds to that of pitch (eg)
        #   8. Add error_sum
        #step 1

        if not self.position_received:
            return

        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9

        if dt < self.sample_time:
            return

        self.last_time = now
        dt = max(dt, 1e-6)

        error = [0.0, 0.0, 0.0]
        error[0] = self.current_state[0] - self.desired_state[0]
        error[1] = self.current_state[1] - self.desired_state[1]
        error[2] = self.current_state[2] - self.desired_state[2]

        #Step 3

        #1. Throttle equation

        #whole p_term for throttle
        self.out_throttle = self.Kp[2] * error[2]

        # d_error multiple of Kd
        d_error = (error[2] - self.prev_error[2]) / dt

        # i_error multiple of Ki
        # i_error = self.error_sum[2] + error[2]
        self.error_sum[2] += error[2] * dt

        # if(self.error_sum[2] < -16):
        #   self.error_sum[2] = -16

        # if(self.error_sum[2] > 16):
        #   self.error_sum[2] = 16

        #out commands = p_term(self.out_throttle) + i_term(ki*(sum(error))+ d_term(kd*(diff(error))))
        #this is the command of PID tuner furter added to the absolute value of PID (which may differ for diffrrent conroller)
        self.out_throttle += (
            self.Kd[2] * d_error + self.Ki[2] * self.error_sum[2]
        )

        self.cmd.rc_throttle = int(1500 + self.out_throttle)

        #2. Pitch Equation
        self.out_pitch = self.Kp[0] * error[0]
        d_error = (error[0] - self.prev_error[0]) / dt

        # i_error = self.error_sum[0] + error[0]
        self.error_sum[0] += error[0] * dt

        # if(self.error_sum[0] < -16):
        #       self.error_sum[0] = -16

        # if(self.error_sum[0] > 16):
        #       self.error_sum[0] = 16

        self.out_pitch += (
            self.Kd[0] * d_error + self.Ki[0] * self.error_sum[0]
        )

        self.cmd.rc_pitch = int(1500 - self.out_pitch)

        #Roll Equation
        self.out_roll = self.Kp[1] * error[1]
        d_error = (error[1] - self.prev_error[1]) / dt

        # i_error = self.error_sum[1] + error[1]
        self.error_sum[1] += error[1] * dt

        # if(self.error_sum[1] < -16):
        #       self.error_sum[1] = -16

        # if(self.error_sum[1] > 16):
        #       self.error_sum[1] = 16

        self.out_roll += (
            self.Kd[1] * d_error + self.Ki[1] * self.error_sum[1]
        )

        self.cmd.rc_roll = int(1500 - self.out_roll)

        # Clamping
        self.cmd.rc_roll = max(
            self.min_values[1],
            min(self.max_values[1], self.cmd.rc_roll)
        )
        self.cmd.rc_pitch = max(
            self.min_values[0],
            min(self.max_values[0], self.cmd.rc_pitch)
        )
        self.cmd.rc_throttle = max(
            self.min_values[2],
            min(self.max_values[2], self.cmd.rc_throttle)
        )
        print(f"Pitch: {self.cmd.rc_pitch}, Roll: {self.cmd.rc_roll}, Throttle: {self.cmd.rc_throttle}, Error: {error}" )

        self.prev_error[0] = error[0]
        self.prev_error[1] = error[1]
        self.prev_error[2] = error[2]

        self.pos_error.pitch_error = float(error[0])
        self.pos_error.roll_error = float(error[1])
        self.pos_error.throttle_error = float(error[2])
        self.pos_error.yaw_error = 0.0
        #------------------------------------------------------------------------------------------------------------------------
        self.command_pub.publish(self.cmd)
        print(f"Pitch: {self.cmd.rc_pitch}, Roll: {self.cmd.rc_roll}, Throttle: {self.cmd.rc_throttle}, Error: {error}")

        # calculate throttle error, pitch error and roll error, then publish it accordingly
        self.pos_error_pub.publish(self.pos_error)


def main(args=None):
    '''Purpose:
    ---
    Starts the standalone PID controller and spins it until shutdown.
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
    swift_pico = Swift_Pico()
    try:
        rclpy.spin(swift_pico)
    except KeyboardInterrupt:
        swift_pico.get_logger().info('KeyboardInterrupt, shutting down.\n')
    finally:
        swift_pico.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()