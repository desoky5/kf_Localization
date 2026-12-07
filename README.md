# kf_localization — EKF / KF sensor fusion on TurtleBot3 (ROS 2 Jazzy, gz-sim 8)

| Node | Fuses | Publishes |
|---|---|---|
| `ekf_odom_imu` | `/odom` twist (v, ω) as prediction input + `/imu` yaw as measurement; state (x, y, θ) | `/ekf/pose` (PoseWithCovarianceStamped), `/ekf/path`, live matplotlib plot |
| `kf_1d_laser` | `/odom` x-displacement as prediction input + front `/scan` range to the wall as measurement; state x | `/filtered_pos` = [KF x, laser-only x, odom x, σ] |

## Run
```bash
cd ~/ros2_ws && colcon build --symlink-install --packages-select kf_localization && source install/setup.bash

# Part A: EKF odom + IMU  (drive with teleop; turn to see the yaw corrections)
ros2 launch kf_localization ekf_odom_imu.launch.py          # plot:=false gui:=false

# Part B: 1-D laser KF  (drive straight forward only, yaw must stay ~0)
ros2 launch kf_localization kf_1d_laser.launch.py           # opens the full-run plot
#   close the plot window (or Ctrl-C) -> PNG + CSV saved to ~/kf_plots/
#   options: plot:=false  rqt_plot:=true  gui:=false

# second terminal, either part
export TURTLEBOT3_MODEL=burger && ros2 run turtlebot3_teleop teleop_keyboard
```

## Notes
* `worlds/lab7_stage1.world` = upstream `turtlebot3_dqn_stage1.world` + `gz-sim-imu-system`.
  Upstream stage 1 omits it, so `/imu` is never published there.
* Front wall inner face is at x = 2.425 − 0.075 = **2.35 m** in the Jazzy world (not 1.9 m as in
  the older ROS 1 world); lidar is mounted at x = −0.032 m. Noise-free laser x at rest: −0.001 m.
* EKF Q is a rate (variance/s), applied as Q·dt; covariance update uses the Joseph form.
* 1-D KF fixes vs. the slide code: Q is added in the prediction, the estimate propagates from
  its own previous value, symmetric front cone `ranges[-5:]+ranges[:5]`, inf/nan dropped.

## Verified (headless sim)
* EKF, circling at v = 0.08 m/s, ω = 0.4 rad/s for 40 s through ±180°: |EKF − IMU yaw| ≤ 1.3°,
  σ_yaw steady at 0.037 rad, σ_x grows 0.53 → 0.81 m (x, y unobserved by the IMU).
* 1-D KF, straight at 0.1 m/s for 18 s with N(0, 0.3²) on the range: RMS error vs odom
  **0.30 m (laser only) → 0.076 m (KF)**.
