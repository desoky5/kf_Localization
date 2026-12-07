"""Full-history plot for the 1-D laser KF (Part B).

Subscribes to /filtered_pos (from kf_1d_laser) and /odom, and draws the WHOLE run,
not a scrolling window like rqt_plot:

  left         : top-down X-Y view of the arena. The robot (blue, at the KF x) moves
                 as the real robot moves; green outline = odometry pose, orange x =
                 laser-only x, blue bar = KF +/- 2 sigma, dotted = laser ray to the wall.
                 The KF only estimates x: y and heading are taken from /odom.
  right top    : position vs time  - KF estimate (+/- 2 sigma band), laser-only x, odom x
  right bottom : error vs odom     - laser-only error and KF error, with running RMS

When the window is closed (or Ctrl-C), the figure is saved as PNG and the raw
samples as CSV in `save_dir` (default ~/kf_plots), ready for the lab report.
"""
import csv
import datetime
import math
import os
import signal
import threading
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


class Kf1dPlot(Node):

    def __init__(self):
        super().__init__('kf_1d_plot')
        self.declare_parameter('save_dir', os.path.expanduser('~/kf_plots'))
        self.declare_parameter('live', True)   # false: no window, just record and save
        self.declare_parameter('arena_half', 2.35)     # inner wall faces at +/- this [m]
        self.declare_parameter('lidar_offset', -0.032)
        self.lock = threading.Lock()
        self.t0 = None
        # KF / odom / sigma at every message (odom rate, ~50 Hz)
        self.t, self.kf, self.odom, self.sigma = [], [], [], []
        # laser-only x, only when a NEW scan arrived (~5 Hz)
        self.lt, self.laser, self.laser_odom = [], [], []
        self.last_laser = None
        # y and heading come from odometry (the 1-D KF only estimates x)
        self.y, self.yaw = [], []
        self.odom_y, self.odom_yaw = 0.0, 0.0
        self.create_subscription(Float64MultiArray, '/filtered_pos', self.cb, 10)
        self.create_subscription(Odometry, '/odom', self.odom_cb, 10)

    def odom_cb(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.odom_y = msg.pose.pose.position.y
            self.odom_yaw = yaw

    def cb(self, msg):
        if len(msg.data) < 4:
            return
        kf, laser, odom, sigma = msg.data[:4]
        # source stamp (sim time of the /odom or /scan msg); fall back to receive time
        now = msg.data[4] if len(msg.data) > 4 else self.get_clock().now().nanoseconds * 1e-9
        with self.lock:
            if self.t0 is None:
                self.t0 = now
            # samples are plotted in the order the filter processed them: keep t monotonic
            t = max(now - self.t0, self.t[-1] if self.t else 0.0)
            self.t.append(t)
            self.kf.append(kf)
            self.odom.append(odom)
            self.sigma.append(sigma)
            self.y.append(self.odom_y)
            self.yaw.append(self.odom_yaw)
            if math.isfinite(laser) and laser != self.last_laser:
                self.last_laser = laser
                self.lt.append(t)
                self.laser.append(laser)
                self.laser_odom.append(odom)

    def snapshot(self):
        with self.lock:
            return (np.array(self.t), np.array(self.kf), np.array(self.odom),
                    np.array(self.sigma), np.array(self.lt), np.array(self.laser),
                    np.array(self.laser_odom), np.array(self.y), np.array(self.yaw))


def rms(e):
    return float(np.sqrt(np.mean(e ** 2))) if e.size else float('nan')


class Figure:

    def __init__(self, plt, arena_half=2.35, lidar_offset=-0.032):
        self.plt = plt
        self.arena = arena_half
        self.lidar_offset = lidar_offset
        self.fig = plt.figure(figsize=(16, 8))
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[2, 1])
        self.axm = self.fig.add_subplot(gs[:, 0])
        self.ax1 = self.fig.add_subplot(gs[0, 1])
        self.ax2 = self.fig.add_subplot(gs[1, 1], sharex=self.ax1)
        self.fig.suptitle('1-D Kalman filter: filtered vs unfiltered x position')
        self._init_map()
        a1, a2 = self.ax1, self.ax2
        self.laser_pts, = a1.plot([], [], '.', color='tab:orange', ms=4, alpha=0.7,
                                  label='laser only (unfiltered)')
        self.odom_line, = a1.plot([], [], '--', color='tab:green', lw=1.2,
                                  label='odometry (reference)')
        self.kf_line, = a1.plot([], [], '-', color='tab:blue', lw=2, label='KF estimate')
        self.band = None
        a1.set_ylabel('x [m]')
        a1.grid(True, alpha=0.3)
        a1.legend(loc='upper left')

        self.laser_err, = a2.plot([], [], '.', color='tab:orange', ms=4, alpha=0.7)
        self.kf_err, = a2.plot([], [], '-', color='tab:blue', lw=1.5)
        a2.axhline(0.0, color='k', lw=0.8)
        a2.set_xlabel('time [s] (sim)')
        a2.set_ylabel('error vs odom [m]')
        a2.grid(True, alpha=0.3)
        self.fig.tight_layout()

    # ---------------- top-down X-Y view ----------------
    def _init_map(self):
        ax, h = self.axm, self.arena
        ax.set_title('Top view (arena)')
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.plot([-h, h, h, -h, -h], [-h, -h, h, h, -h], 'k-', lw=4, solid_capstyle='butt')
        ax.text(h - 0.05, 0.0, 'wall', rotation=90, ha='right', va='center', fontsize=8)
        ax.set_xlim(-h - 0.2, h + 0.2)
        ax.set_ylim(-h - 0.2, h + 0.2)
        self.m_odom_trail, = ax.plot([], [], '--', color='tab:green', lw=1, label='odometry path')
        self.m_kf_trail, = ax.plot([], [], '-', color='tab:blue', lw=1.5, label='KF path')
        self.m_laser, = ax.plot([], [], 'x', color='tab:orange', ms=5, alpha=0.5,
                                label='laser-only x (last 15)')
        self.m_ray, = ax.plot([], [], ':', color='tab:orange', lw=1.2)
        self.m_sigma, = ax.plot([], [], '|-', color='tab:blue', lw=2, ms=12,
                                label='KF \u00b12\u03c3')
        self.m_ghost = ax.fill([0], [0], fill=False, ec='tab:green', lw=1.5,
                               ls='--', label='odometry pose')[0]
        self.m_robot = ax.fill([0], [0], fc='tab:blue', ec='navy', alpha=0.85,
                               label='robot (KF x)')[0]
        ax.legend(loc='upper left', fontsize=8)

    @staticmethod
    def _robot_shape(x, y, yaw, r=0.12):
        """Circle-ish body with a pointed nose, like the TB3 seen from above."""
        a = np.linspace(0.35, 2 * np.pi - 0.35, 20)
        pts = np.vstack(([1.6 * r], [0.0]))
        body = np.vstack((r * np.cos(a), r * np.sin(a)))
        pts = np.hstack((pts, body, pts))
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        return (rot @ pts + np.array([[x], [y]])).T

    def _draw_map(self, t, kf, odom, sigma, lt, laser, lodom, y, yaw):
        if t.size == 0:
            return
        self.m_odom_trail.set_data(odom, y)
        self.m_kf_trail.set_data(kf, y)
        xk, yk, th, sg = kf[-1], y[-1], yaw[-1], sigma[-1]
        self.m_robot.set_xy(self._robot_shape(xk, yk, th))
        self.m_ghost.set_xy(self._robot_shape(odom[-1], yk, th))
        self.m_sigma.set_data([xk - 2 * sg, xk + 2 * sg], [yk + 0.25, yk + 0.25])
        if lt.size:
            n = min(15, lt.size)
            ly = np.interp(lt[-n:], t, y)
            self.m_laser.set_data(laser[-n:], ly)
        # lidar ray from the scanner to the front wall (straight ahead)
        sx = odom[-1] + self.lidar_offset * math.cos(th)
        sy = yk + self.lidar_offset * math.sin(th)
        c = math.cos(th)
        d = (self.arena - sx) / c if c > 0.2 else 0.0
        self.m_ray.set_data([sx, sx + d * c], [sy, sy + d * math.sin(th)])

    def draw(self, data):
        self._draw_map(*data)
        t, kf, odom, sigma, lt, laser, lodom = data[:7]
        if t.size == 0:
            return
        self.kf_line.set_data(t, kf)
        self.odom_line.set_data(t, odom)
        self.laser_pts.set_data(lt, laser)
        if self.band is not None:
            self.band.remove()
        self.band = self.ax1.fill_between(t, kf - 2 * sigma, kf + 2 * sigma,
                                          color='tab:blue', alpha=0.15, lw=0)

        e_kf = kf - odom
        e_laser = laser - lodom
        self.kf_err.set_data(t, e_kf)
        self.laser_err.set_data(lt, e_laser)
        self.kf_err.set_label(f'KF error   (RMS {rms(e_kf):.3f} m)')
        self.laser_err.set_label(f'laser error (RMS {rms(e_laser):.3f} m)')
        self.ax2.legend(loc='upper left')

        for ax in (self.ax1, self.ax2):
            ax.relim()
            ax.autoscale_view()
        self.ax1.set_xlim(0.0, max(t[-1], 1.0))

    def save(self, node, data):
        t, kf, odom, sigma, lt, laser, lodom, y, yaw = data
        if t.size == 0:
            node.get_logger().warn('No /filtered_pos data received: nothing saved.')
            return
        out = node.get_parameter('save_dir').value
        os.makedirs(out, exist_ok=True)
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        png = os.path.join(out, f'kf_1d_{stamp}.png')
        self.draw(data)
        self.fig.savefig(png, dpi=150)
        with open(os.path.join(out, f'kf_1d_{stamp}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'kf_x', 'odom_x', 'odom_y', 'odom_yaw', 'kf_sigma', 'laser_x'])
            li = {round(a, 6): b for a, b in zip(lt, laser)}
            for i in range(t.size):
                w.writerow([f'{t[i]:.4f}', kf[i], odom[i], y[i], yaw[i], sigma[i],
                            li.get(round(t[i], 6), '')])
        node.get_logger().info(
            f'Saved {png} (+ .csv). RMS vs odom: laser {rms(laser - lodom):.3f} m, '
            f'KF {rms(kf - odom):.3f} m')


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def main(args=None):
    rclpy.init(args=args)
    # launch escalates to SIGTERM; background shells ignore SIGINT -> still save the plot
    signal.signal(signal.SIGTERM, _raise_interrupt)
    node = Kf1dPlot()
    live = node.get_parameter('live').value

    import matplotlib
    if not live:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def spin():
        try:
            rclpy.spin(node)
        except Exception:
            pass

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()
    fig = Figure(plt, node.get_parameter('arena_half').value,
                 node.get_parameter('lidar_offset').value)
    try:
        if live:
            plt.ion()
            plt.show()
            while rclpy.ok() and plt.fignum_exists(fig.fig.number):
                fig.draw(node.snapshot())
                plt.pause(0.2)
        else:
            while rclpy.ok():
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        fig.save(node, node.snapshot())
        if rclpy.ok():
            rclpy.shutdown()          # wakes the spin thread
        spin_thread.join(timeout=2.0)
        node.destroy_node()


if __name__ == '__main__':
    main()
