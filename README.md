# Stereo Visual Odometry with EKF Refinement

Estimates a vehicle's 2D trajectory from stereo images alone, with no LiDAR or IMU, and evaluates it against GPS ground truth on four KITTI sequences.

Across four KITTI drives, EKF refinement reduced absolute trajectory error by **6–17%**. On drive 0005, relative pose error fell **25.5%**, from **0.680 m to 0.507 m**.

![Drive 0005 demo showing stereo feature matches, live trajectories, and trajectory error](figures/kitti_0005_demo.gif)

*Drive 0005. Stereo feature matches appear above the live trajectory and error comparisons.*

## Method

1. Detect Shi-Tomasi corners and track them with Lucas-Kanade optical flow.
2. Triangulate 3D points from left/right disparity.
3. Estimate camera motion with PnP and RANSAC, which also rejects many moving-object features.
4. Refine the planar pose (x, z, yaw) with an Extended Kalman Filter.
5. Align with ground truth (Umeyama) and compute trajectory error live.

The nodes communicate over ROS topics: `stereo_vo` → `ekf_optimization` → `evaluation_combined`.

## Results

RMS error in metres, before and after the EKF:

| KITTI sequence | ATE, odometry only | ATE, with EKF | Change |
|---|---|---|---|
| 09_26 drive 0005 | 1.468 | 1.361 | −7% |
| 09_26 drive 0011 | 1.925 | 1.590 | −17% |
| 09_29 drive 0013 | 2.426 | 2.292 | −6% |
| 09_26 drive 0026 | 0.068 | 0.057 | −17% |

Relative pose error fell by up to 26%, but rose slightly on the near-stationary sequence 0026 (0.058 → 0.065).

![Trajectory and error, sequence 0011](figures/trajectory_0011.png)

*Drive 0011. The EKF reduced absolute trajectory error from 1.93 m to 1.59 m after alignment to GPS ground truth.*

## Run

Use ROS Noetic on Linux. Place this repository under the `src/` directory of a catkin workspace. The package name is `kitti_slam`. From the workspace root, install dependencies and build.

```bash
source /opt/ros/noetic/setup.bash
rosdep install --from-paths src --ignore-src -r -y
catkin_make
source devel/setup.bash
```

Start `roscore` in a separate terminal before converting a synchronized KITTI Raw drive. The converter expects `image_02/data` and `image_03/data` inside the drive folder. Include `oxts/data` to evaluate against GPS ground truth.

```bash
rosrun kitti_slam kitti_to_rosbag_with_gt.py "/path/to/KITTI/2011_09_29/2011_09_29_drive_0013_sync" "$PWD/kitti_drive_0013.bag"
roslaunch kitti_slam kitti_slam.launch bag:="$PWD/kitti_drive_0013.bag"
```

Download KITTI separately. The source uses fixed camera parameters from the coursework. Check the calibration before comparing other drives. The results above come from the course report.

## Credits

University coursework, University of Alberta, 2025. Acknowledgment: Muhammad Haris.
