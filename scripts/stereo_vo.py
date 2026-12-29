#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation as R
import message_filters

class StereoVO:
    def __init__(self):
        rospy.init_node("stereo_vo", anonymous=True)
        self.left_sub = message_filters.Subscriber("/camera/left/image_raw", Image)
        self.right_sub = message_filters.Subscriber("/camera/right/image_raw", Image)
        self.ts = message_filters.ApproximateTimeSynchronizer([self.left_sub, self.right_sub], queue_size=10, slop=0.1)
        self.ts.registerCallback(self.image_callback)

        self.odom_pub = rospy.Publisher("/camera/pose", Odometry, queue_size=10)
        self.pose_pub = rospy.Publisher("/trajectory", PoseStamped, queue_size=10)

        self.bridge = CvBridge()

        # Stereo calibration parameters
        self.K = np.array([[721.5377, 0, 609.5593],
                           [0, 721.5377, 172.8540],
                           [0, 0, 1]])
        self.baseline = 0.54  # meters (based on KITTI)

        # For inter-frame tracking
        self.prev_left_gray = None
        self.prev_pts = None           # 2D features in left image (Nx1x2)
        self.prev_3d_points = None     # Corresponding 3D points (N x 3)
        self.matched_img = None

        # Parameters for feature detection and optical flow
        self.feature_params = dict(maxCorners=1000, qualityLevel=0.01, minDistance=7, blockSize=7)
        self.lk_params = dict(winSize=(21, 21), maxLevel=3,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

        # Global pose (4x4 identity matrix)
        self.global_pose = np.eye(4)

    def image_callback(self, left_msg, right_msg):
        # Convert images to grayscale
        left_img = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding="bgr8")
        right_img = self.bridge.imgmsg_to_cv2(right_msg, desired_encoding="bgr8")
        left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

        # Initialization: first frame processing
        if self.prev_left_gray is None:
            self.prev_left_gray = left_gray.copy()
            # Detect features in left image
            self.prev_pts = cv2.goodFeaturesToTrack(left_gray, mask=None, **self.feature_params)
            # Track features from left to right image using LK optical flow
            pts_right, status, err = cv2.calcOpticalFlowPyrLK(left_gray, right_gray, self.prev_pts, None, **self.lk_params)
            valid_idx = status.flatten() == 1
            self.prev_pts = self.prev_pts[valid_idx]
            pts_right = pts_right[valid_idx]
            # Compute 3D points from stereo matching
            self.prev_3d_points, valid_mask = self.compute_3d_points(self.prev_pts, pts_right)
            # Filter 2D points so they match the computed valid 3D points
            self.prev_pts = self.prev_pts[valid_mask]
            return

        # Detect features in current left image
        curr_features = cv2.goodFeaturesToTrack(left_gray, mask=None, **self.feature_params)

        # Track features from previous left image to current left image using LK optical flow
        curr_features_tracked, status, err = cv2.calcOpticalFlowPyrLK(self.prev_left_gray, left_gray, self.prev_pts, curr_features, **self.lk_params)
        valid_idx = status.flatten() == 1
        prev_features_valid = self.prev_pts[valid_idx]
        curr_features_valid = curr_features_tracked[valid_idx]
        # Get corresponding 3D points for these features
        prev_3d_valid = self.prev_3d_points[valid_idx]

        # If enough correspondences, use PnP to compute current pose
        if len(prev_3d_valid) >= 6:
            ret, rvec, tvec, inliers = cv2.solvePnPRansac(prev_3d_valid, curr_features_valid, self.K, None)
            # Force the height to zero
            tvec = tvec.flatten()
            tvec[1] = 0
            if ret:
                R_mat, _ = cv2.Rodrigues(rvec)
                T = np.eye(4)
                T[:3, :3] = R_mat
                T[:3, 3] = tvec.flatten()
                # Update global pose
                self.global_pose = self.global_pose @ np.linalg.inv(T)
                self.publish_pose(self.global_pose)
            else:
                rospy.logwarn("PnP failed to find a solution.")
        else:
            rospy.logwarn("Not enough 3D-2D correspondences for PnP.")

        # Convert valid feature points to KeyPoint objects for visualization
        prev_kpts = [cv2.KeyPoint(x=pt[0][0], y=pt[0][1], size=10) for pt in prev_features_valid]
        curr_kpts = [cv2.KeyPoint(x=pt[0][0], y=pt[0][1], size=10) for pt in curr_features_valid]
        matches = [cv2.DMatch(_queryIdx=i, _trainIdx=i, _distance=0) for i in range(len(prev_kpts))]
        matched_img = cv2.drawMatches(self.prev_left_gray, prev_kpts,
                                      left_gray, curr_kpts, matches, None, flags=2)
        self.matched_img = matched_img.copy()

        # Update previous frame data for next iteration
        self.prev_left_gray = left_gray.copy()
        self.prev_pts = curr_features_valid.reshape(-1, 1, 2)

        # Compute new stereo depth by tracking features from left to right
        pts_right, status, err = cv2.calcOpticalFlowPyrLK(left_gray, right_gray, self.prev_pts, None, **self.lk_params)
        valid_idx = status.flatten() == 1
        self.prev_pts = self.prev_pts[valid_idx]
        pts_right = pts_right[valid_idx]
        self.prev_3d_points, valid_mask = self.compute_3d_points(self.prev_pts, pts_right)
        self.prev_pts = self.prev_pts[valid_mask]

        # Update the previous color image for next visualization
        self.prev_left_color = left_img.copy()

    def compute_3d_points(self, features_left, features_right):
        focal = self.K[0, 0]
        cx = self.K[0, 2]
        cy = self.K[1, 2]
        points_3d = []
        valid_list = []
        for i, (pt_left_arr, pt_right_arr) in enumerate(zip(features_left, features_right)):
            # Extract the u (x) and v (y) coordinates from the left image
            u_left = pt_left_arr[0, 0]
            v_left = pt_left_arr[0, 1]
            # Extract u from right image (v coordinate should be similar for rectified images)
            u_right = pt_right_arr[0, 0]
            # Compute disparity (we only use the horizontal component)
            disparity = u_left - u_right
            if disparity <= 0:
                valid_list.append(False)
                continue
            Z = (focal * self.baseline) / disparity
            X = (u_left - cx) * Z / focal
            Y = (v_left - cy) * Z / focal
            points_3d.append([X, Y, Z])
            valid_list.append(True)
        return np.array(points_3d), np.array(valid_list)

    def publish_pose(self, pose):
        from nav_msgs.msg import Odometry
        from geometry_msgs.msg import PoseStamped
        odom = Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = "map"
        odom.pose.pose.position.x = pose[0, 3]
        odom.pose.pose.position.y = pose[1, 3]
        odom.pose.pose.position.z = pose[2, 3]
        r = R.from_matrix(pose[:3, :3])
        q = r.as_quat()
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        self.odom_pub.publish(odom)

        ps = PoseStamped()
        ps.header = odom.header
        ps.pose = odom.pose.pose
        self.pose_pub.publish(ps)
        rospy.loginfo("Published pose: %s", str(pose[:3, 3]))

def main():
    cv2.namedWindow("Feature Matching", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Feature Matching", 2400, 300)
    stereo_vo = StereoVO()
    rate = rospy.Rate(30)  # 30 Hz
    while not rospy.is_shutdown():
        if stereo_vo.matched_img is not None:
            cv2.imshow("Feature Matching", stereo_vo.matched_img)
        key = cv2.waitKey(1) & 0xFF
        # Exit if the ESC key is pressed
        if key == 27:
            break
        rate.sleep()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
