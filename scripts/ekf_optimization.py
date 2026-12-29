#!/usr/bin/env python3

import rospy
import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation as R

class EKF2DNode:
    def __init__(self):
        rospy.init_node("ekf_optimization_2d_node", anonymous=True)
        rospy.loginfo("2D EKF Optimization Node started.")

        # Initialize 3D state vector (3x1): [x, z, yaw]
        self.x = np.zeros((3, 1))
        # Initialize 3x3 covariance matrix
        self.P = np.eye(3) * 1.0

        # Process noise covariance (3x3)
        self.Q = np.eye(3) * 0.01
        # Measurement noise covariance (3x3)
        self.R = np.eye(3) * 0.1

        self.refined_pose_pub = rospy.Publisher("/trajectory_refined", PoseStamped, queue_size=10)
        self.vo_sub = rospy.Subscriber("/trajectory", PoseStamped, self.vo_callback)

    def vo_callback(self, msg):
        # Extract position from the message (we use x and z)
        pos = msg.pose.position
        # Convert to Euler angles
        quat = [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]
        euler = R.from_quat(quat).as_euler('xyz', degrees=False)
        # We use only x, z and yaw
        z_meas = np.array([[pos.x],
                           [pos.z],
                           [euler[2]]])
        rospy.loginfo("Received VO measurement (2D): %s", str(z_meas.flatten()))

        # Prediction step (constant model: state remains unchanged)
        x_pred = self.x
        P_pred = self.P + self.Q

        # Measurement update (H = identity since measurement directly corresponds to state)
        H = np.eye(3)
        S = H @ P_pred @ H.T + self.R
        K = P_pred @ H.T @ np.linalg.inv(S)

        # Innovation (residual)
        y = z_meas - H @ x_pred

        # Update state and covariance
        self.x = x_pred + K @ y
        self.P = (np.eye(3) - K @ H) @ P_pred

        rospy.loginfo("2D EKF updated state: %s", self.x.flatten())
        self.publish_refined_pose()

    def publish_refined_pose(self):
        tvec = self.x[:2].flatten()  # x and z
        yaw = self.x[2, 0]
        # Create a quaternion from roll=0, pitch=0, yaw=yaw
        # We use 'zyx' so that the yaw corresponds to rotation about y-axis in camera coords
        quat = R.from_euler('zyx', [yaw, 0, 0], degrees=False).as_quat()

        ps = PoseStamped()
        ps.header.stamp = rospy.Time.now()
        ps.header.frame_id = "map"
        ps.pose.position.x = self.x[0, 0]
        ps.pose.position.y = 0      # height forced to zero
        ps.pose.position.z = self.x[1, 0]
        ps.pose.orientation.x = quat[0]
        ps.pose.orientation.y = quat[1]
        ps.pose.orientation.z = quat[2]
        ps.pose.orientation.w = quat[3]
        self.refined_pose_pub.publish(ps)
        rospy.loginfo("Published 2D refined pose: [%f, 0, %f] with yaw = %f", self.x[0,0], self.x[1,0], self.x[2,0])

if __name__ == '__main__':
    try:
        ekf_2d_node = EKF2DNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
