#!/usr/bin/env python3

"""
  rosrun kitti_slam kitti_to_rosbag_with_gt.py <dataset_path> <output_bag>

  rosrun kitti_slam kitti_to_rosbag_with_gt.py /path/to/KITTI/2011_09_29/2011_09_29_drive_0013_sync kitti_drive_0013.bag
"""

import rospy
import rosbag
import cv2
import os
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped
from pyproj import Transformer

# Convert from WGS84 (EPSG:4326) to UTM zone 32N (EPSG:32632)
transformer = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)

def load_oxts_data(dataset_path):

    oxts_dir = os.path.join(dataset_path, "oxts", "data")
    if not os.path.isdir(oxts_dir):
        rospy.logerr("OXTS directory not found: %s", oxts_dir)
        return []
    oxts_files = sorted(os.listdir(oxts_dir))
    oxts_data = []
    for f in oxts_files:
        with open(os.path.join(oxts_dir, f), 'r') as fp:
            values = list(map(float, fp.readline().strip().split()))
            oxts_data.append(values)
    return oxts_data

def oxts_to_pose(oxts):
    # Extract latitude, longitude, and altitude from OXTS data.
    lat = oxts[0]
    lon = oxts[1]
    alt = oxts[2]

    # Convert from WGS84 to UTM (x, y) coordinates.
    utm_x, utm_y = transformer.transform(lon, lat)  # order is (lon, lat) with always_xy=True

    # Get orientation from roll, pitch, yaw (in radians)
    roll, pitch, yaw = oxts[3], oxts[4], oxts[5]
    # Compute the rotation quaternion using the 'xyz' Euler convention
    from scipy.spatial.transform import Rotation as R
    r = R.from_euler('xyz', [roll, pitch, yaw])
    quat = r.as_quat()  # [x, y, z, w]

    pose = {
        'x': utm_x,
        'y': utm_y,
        'z': alt,
        'quat': quat
    }
    return pose

def write_rosbag(dataset_path, bag_filename):
    bridge = CvBridge()
    bag = rosbag.Bag(bag_filename, 'w')

    # For KITTI raw color stereo: images in image_02/data (left) and image_03/data (right)
    left_dir = os.path.join(dataset_path, "image_02", "data")
    right_dir = os.path.join(dataset_path, "image_03", "data")
    left_images = sorted(os.listdir(left_dir))
    right_images = sorted(os.listdir(right_dir))

    # Load OXTS (our ground truth)
    oxts_data = load_oxts_data(dataset_path)
    if not oxts_data:
        rospy.logwarn("No OXTS data found; ground truth will not be published.")

    for i in range(len(left_images)):
        timestamp = rospy.Time.from_sec(i * 0.1) # 0.1 sec per frame

        left_img_path = os.path.join(left_dir, left_images[i])
        right_img_path = os.path.join(right_dir, right_images[i])

        left_img = cv2.imread(left_img_path, cv2.IMREAD_COLOR)
        right_img = cv2.imread(right_img_path, cv2.IMREAD_COLOR)

        if left_img is None or right_img is None:
            rospy.logwarn("Skipping frame %d: Cannot load images.", i)
            continue

        left_msg = bridge.cv2_to_imgmsg(left_img, encoding='bgr8')
        right_msg = bridge.cv2_to_imgmsg(right_img, encoding='bgr8')
        left_msg.header.stamp = timestamp
        right_msg.header.stamp = timestamp

        bag.write('/camera/left/image_raw', left_msg, t=timestamp)
        bag.write('/camera/right/image_raw', right_msg, t=timestamp)

        # Publish ground truth from OXTS if available
        if i < len(oxts_data):
            pose_info = oxts_to_pose(oxts_data[i])
            pose_msg = PoseStamped()
            pose_msg.header.stamp = timestamp
            pose_msg.header.frame_id = 'map'
            pose_msg.pose.position.x = pose_info['x']
            pose_msg.pose.position.y = pose_info['y']
            pose_msg.pose.position.z = pose_info['z']
            quat = pose_info['quat']
            pose_msg.pose.orientation.x = quat[0]
            pose_msg.pose.orientation.y = quat[1]
            pose_msg.pose.orientation.z = quat[2]
            pose_msg.pose.orientation.w = quat[3]
            bag.write('/gps', pose_msg, t=timestamp)

    bag.close()
    rospy.loginfo("Rosbag written to %s", bag_filename)

if __name__ == '__main__':
    rospy.init_node('kitti_to_rosbag_with_gt_node', anonymous=True)

    import sys
    if len(sys.argv) < 3:
        print("Usage: kitti_to_rosbag_with_gt.py <dataset_path> <output_bag>")
        print("Example:")
        print("  rosrun kitti_slam kitti_to_rosbag_with_gt.py /path/to/KITTI/2011_09_29/2011_09_29_drive_0013_sync kitti_drive_0013.bag")
        sys.exit(1)

    dataset_path = sys.argv[1]
    bag_filename = sys.argv[2]

    write_rosbag(dataset_path, bag_filename)
