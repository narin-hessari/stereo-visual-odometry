#!/usr/bin/env python3

import rospy
import csv
import os
import numpy as np
from geometry_msgs.msg import PoseStamped
import message_filters
import matplotlib.pyplot as plt

def umeyama_alignment(source, target):
    assert source.shape == target.shape
    n = source.shape[0]
    mu_source = np.mean(source, axis=0)
    mu_target = np.mean(target, axis=0)
    X = source - mu_source
    Y = target - mu_target
    sigma2 = np.sum(X**2) / n
    H_cov_matrix = np.dot(Y.T, X) / n
    U, D, Vt = np.linalg.svd(H_cov_matrix)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2,2] = -1
    R_mat = np.dot(U, np.dot(S, Vt))
    scale = np.sum(D * S.diagonal()) / sigma2
    t = mu_target - scale * np.dot(R_mat, mu_source)
    return scale, R_mat, t

class EvaluationCombinedNode:
    def __init__(self):
        rospy.init_node("evaluation_combined_node", anonymous=True)
        rospy.loginfo("Combined Evaluation Node started.")

        self.vo_sub = message_filters.Subscriber("/trajectory", PoseStamped)
        self.refined_sub = message_filters.Subscriber("/trajectory_refined", PoseStamped)
        self.gps_sub = message_filters.Subscriber("/gps", PoseStamped)
        self.timestamps = []

        # Synchronize messages (0.1 sec slop)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.vo_sub, self.refined_sub, self.gps_sub], queue_size=30, slop=0.1)
        self.ts.registerCallback(self.sync_callback)

        # Each is a list of [x, y, z]
        self.vo_positions = []
        self.refined_positions = []
        self.gps_positions = []

        # Success rate threshold (meters)
        self.threshold_distance = 3.5

        # Saving CSV file
        self.csv_filename = os.path.join(os.getenv("HOME"), "evaluation_metrics.csv")
        write_header = not os.path.isfile(self.csv_filename)
        self.csv_file = open(self.csv_filename, "a")
        self.csv_writer = csv.writer(self.csv_file)
        if write_header:
            header = ["Timestamp",
                      "Overall ATE (no Opt)", "Overall RPE (no Opt)", "Success Rate (no Opt)",
                      "Overall ATE (with Opt)", "Overall RPE (with Opt)", "Success Rate (with Opt)"]
            self.csv_writer.writerow(header)
            self.csv_file.flush()

        # Real-time plotting
        self.fig, (self.ax_traj, self.ax_err) = plt.subplots(1, 2, figsize=(13, 5))
        self.ax_traj.set_xlabel('Lateral (x) [m]')
        self.ax_traj.set_ylabel('Forward (z) [m]')
        self.ax_traj.set_title('2D Trajectories')
        self.ax_traj.legend()
        self.ax_err.set_xlabel('Time [s]')
        self.ax_err.set_ylabel('Error')
        self.ax_err.set_title('ATE and RPE Errors')
        self.ax_err.legend()
        self.plot_filename = os.path.join(os.getenv("HOME"), "trajectory_plot_2D.png")

        self.timestamps = []
        self.ate_vo_list = []
        self.ate_ref_list = []
        self.rpe_vo_list = []
        self.rpe_ref_list = []

    def sync_callback(self, vo_msg, refined_msg, gps_msg):
        vo = vo_msg.pose.position
        refined = refined_msg.pose.position
        gps = gps_msg.pose.position
        vo_vec = np.array([vo.x, vo.y, vo.z])
        refined_vec = np.array([refined.x, refined.y, refined.z])
        gps_vec = np.array([gps.x, gps.y, gps.z])
        timestamp = vo_msg.header.stamp.to_sec()

        self.vo_positions.append(vo_vec)
        self.refined_positions.append(refined_vec)
        self.gps_positions.append(gps_vec)

        # Compute metrics only if at least two keyframes are available
        if len(self.vo_positions) >= 2:
            vo_arr = np.array(self.vo_positions)
            refined_arr = np.array(self.refined_positions)
            gps_arr = np.array(self.gps_positions)

            # Align trajectories using Umeyama algorithm (3D alignment)
            scale_vo, R_vo, t_vo = umeyama_alignment(vo_arr, gps_arr)
            vo_aligned = scale_vo * np.dot(vo_arr, R_vo.T) + t_vo

            scale_ref, R_ref, t_ref = umeyama_alignment(refined_arr, gps_arr)
            refined_aligned = scale_ref * np.dot(refined_arr, R_ref.T) + t_ref

            # For 2D evaluation, use lateral (x) and forward (z) components
            vo_2d = vo_aligned[:, [0, 2]]
            refined_2d = refined_aligned[:, [0, 2]]
            gps_2d = gps_arr[:, [0, 2]]

            # ATE
            ate_vo = np.sqrt(np.mean(np.linalg.norm(vo_2d - gps_2d, axis=1) ** 2))
            ate_ref = np.sqrt(np.mean(np.linalg.norm(refined_2d - gps_2d, axis=1) ** 2))

            # RPE
            rpe_vo = self.compute_rpe(vo_aligned, gps_arr)
            rpe_ref = self.compute_rpe(refined_aligned, gps_arr)

            # Success Rate
            sr_vo = self.compute_success_rate(vo_2d, gps_2d)
            sr_ref = self.compute_success_rate(refined_2d, gps_2d)

            rospy.loginfo("Time: %.2f, Overall ATE (no Opt): %.4f m, RPE (no Opt): %.4f m, SR (no Opt): %.2f m",
                          timestamp, ate_vo, rpe_vo, sr_vo)
            rospy.loginfo("Time: %.2f, Overall ATE (with Opt): %.4f m, RPE (with Opt): %.4f m, SR (with Opt): %.2f m",
                          timestamp, ate_ref, rpe_ref, sr_ref)

            # Saving CSV file
            row = [timestamp, ate_vo, rpe_vo, sr_vo, ate_ref, rpe_ref, sr_ref]
            self.csv_writer.writerow(row)
            self.csv_file.flush()

            self.timestamps.append(timestamp)
            self.ate_vo_list.append(ate_vo)
            self.ate_ref_list.append(ate_ref)
            self.rpe_vo_list.append(rpe_vo)
            self.rpe_ref_list.append(rpe_ref)

            self.update_plot(vo_2d, refined_2d, gps_2d)

    def compute_rpe(self, traj, gps_traj):
        squared_errors = []
        for i in range(1, traj.shape[0]):
            delta_est = traj[i] - traj[i-1]
            delta_gt = gps_traj[i] - gps_traj[i-1]
            error = np.linalg.norm(delta_est - delta_gt)
            squared_errors.append(error ** 2)
        return np.sqrt(np.mean(squared_errors)) if squared_errors else 0

    def compute_success_rate(self, traj_2d, gps_traj_2d):
        success_count = 0
        for est, gt in zip(traj_2d, gps_traj_2d):
            if np.linalg.norm(est - gt) <= self.threshold_distance:
                success_count += 1
        return (success_count / len(traj_2d)) * 100

    def update_plot(self, vo_2d, refined_2d, gps_2d):
        self.ax_traj.clear()
        self.ax_traj.plot(gps_2d[:, 0], gps_2d[:, 1], 'g-', label='GPS (Ground Truth)')
        self.ax_traj.plot(vo_2d[:, 0], vo_2d[:, 1], 'b--', label='VO 2D')
        self.ax_traj.plot(refined_2d[:, 0], refined_2d[:, 1], 'r-.', label='Refined 2D')
        self.ax_traj.set_xlabel('Lateral (x) [m]')
        self.ax_traj.set_ylabel('Forward (z) [m]')
        self.ax_traj.set_title('2D Trajectories')
        self.ax_traj.legend()
        # We set axis limits with a margin
        margin = 5.0
        x_min = min(np.min(gps_2d[:, 0]), np.min(vo_2d[:, 0]), np.min(refined_2d[:, 0])) - margin
        x_max = max(np.max(gps_2d[:, 0]), np.max(vo_2d[:, 0]), np.max(refined_2d[:, 0])) + margin
        y_min = min(np.min(gps_2d[:, 1]), np.min(vo_2d[:, 1]), np.min(refined_2d[:, 1])) - margin
        y_max = max(np.max(gps_2d[:, 1]), np.max(vo_2d[:, 1]), np.max(refined_2d[:, 1])) + margin
        self.ax_traj.set_xlim(x_min, x_max)
        self.ax_traj.set_ylim(y_min, y_max)

        self.ax_err.clear()
        self.ax_err.plot(self.timestamps, self.ate_vo_list, 'b--', label='ATE VO')
        self.ax_err.plot(self.timestamps, self.ate_ref_list, 'r-.', label='ATE Refined')
        self.ax_err.set_xlabel('Time [s]')
        self.ax_err.set_ylabel('Error')
        self.ax_err.set_title('ATE Errors')
        self.ax_err.legend()
        # Adjust error axis limits dynamically if there is data
        if self.timestamps:
            self.ax_err.set_xlim(min(self.timestamps), max(self.timestamps))
            all_errors = self.ate_vo_list + self.ate_ref_list
            if all_errors:
                self.ax_err.set_ylim(min(all_errors) - 0.1, max(all_errors) + 0.1)

        # plt.pause(0.001)
        self.fig.savefig(self.plot_filename)
        rospy.loginfo("Trajectory and error plot saved to %s", self.plot_filename)

if __name__ == "__main__":
    try:
        node = EvaluationCombinedNode()
        plt.show(block=True)
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
