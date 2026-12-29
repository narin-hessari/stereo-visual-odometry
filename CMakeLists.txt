cmake_minimum_required(VERSION 3.0.2)
project(kitti_slam)

find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  geometry_msgs
  message_filters
  nav_msgs
  rospy
  sensor_msgs
)

catkin_package(CATKIN_DEPENDS
  cv_bridge
  geometry_msgs
  message_filters
  nav_msgs
  rospy
  sensor_msgs
)

catkin_install_python(PROGRAMS
  scripts/ekf_optimization.py
  scripts/evaluation_combined.py
  scripts/kitti_to_rosbag_with_gt.py
  scripts/stereo_vo.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
