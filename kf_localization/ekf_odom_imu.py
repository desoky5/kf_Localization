"""Part A: EKF fusing wheel odometry (prediction) with IMU yaw (correction).

State      x = [x, y, theta]^T            (odom frame)
Input      u = [v, w]^T                   (from /odom twist, base_footprint frame)
Measurement z = theta_imu                 (yaw from /imu quaternion)

Predict:  x <- f(x, u)          P <- F P F^T + Q      (F = df/dx at current x)
Update:   y = wrap(z - H x)     S = H P H^T + R
          K = P H^T S^-1        x <- x + K y          P <- (I-KH)P(I-KH)^T + K R K^T
"""
import math
import threading

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu


def normalize_angle(a):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quaternion(q):
    """Yaw (rotation about z) from a geometry_msgs Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class EkfOdomImu(Node):

    def __init__(self):
        super().__init__('ekf_odom_imu')

        self.declare_parameter('rate_hz', 50.0)
        # Process noise as a *rate* (variance per second); Q_k = Q_c * dt.
        # The slide adds diag(0.1,0.1,0.05) every step: at 50 Hz that is 5 m^2/s
        # of x/y variance, so the ellipse explodes. Scaling by dt makes Q rate-independent.
        self.declare_parameter('q_diag', [0.01, 0.01, 0.01])
        self.declare_parameter('r_yaw', 0.01)                # IMU yaw variance [rad^2]
        self.declare_parameter('p0_diag', [0.1, 0.1, 0.1])   # initial covariance
        self.declare_parameter('plot', True)

        # --- 1. State vector & initialization (slide 3) ---
        self.x = np.zeros((3, 1))
        self.P = np.diag(self.get_parameter('p0_diag').value)
        self.Qc = np.diag(self.get_parameter('q_diag').value)
        self.R = np.array([[self.get_parameter('r_yaw').value]])
        self.H = np.array([[0.0, 0.0, 1.0]])

        self.v = 0.0
        self.w = 0.0
        self.z_yaw = 0.0
        self.imu_received = False
        self.odom_pose = (0.0, 0.0)   # raw dead-reckoned pose, for comparison
        self.last_time = None
        self.lock = threading.Lock()

        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(Imu, '/imu', self.imu_callback, 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/ekf/pose', 10)
        self.path_pub = self.create_publisher(Path, '/ekf/path', 10)
        self.path = Path()
        self.path.header.frame_id = 'odom'

        period = 1.0 / self.get_parameter('rate_hz').value
        self.create_timer(period, self.filter_loop)
        self.get_logger().info('EKF (odom + IMU yaw) started')

    # ---------------- callbacks (slide 8) ----------------
    def odom_callback(self, msg):
        # twist is expressed in the child frame (base_footprint): v is forward speed
        with self.lock:
            self.v = msg.twist.twist.linear.x
            self.w = msg.twist.twist.angular.z
            self.odom_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def imu_callback(self, msg):
        with self.lock:
            self.z_yaw = yaw_from_quaternion(msg.orientation)
            self.imu_received = True

    # ---------------- filter loop (50 Hz) ----------------
    def filter_loop(self):
        now = self.get_clock().now()          # sim time when use_sim_time:=true
        if self.last_time is None:
            self.last_time = now
            return
        dt = (now - self.last_time).nanoseconds * 1e-9
        self.last_time = now
        if dt <= 0.0 or dt > 0.5:             # clock reset / stall: skip the step
            return

        with self.lock:
            v, w = self.v, self.w
            z = self.z_yaw
            do_update = self.imu_received
            self.imu_received = False

            self.predict(v, w, dt)
            if do_update:
                self.update(z)
            x, P = self.x.copy(), self.P.copy()

        self.publish(x, P, now)

    def predict(self, v, w, dt):
        th = self.x[2, 0]
        # --- 3. Jacobian F, evaluated at the *prior* theta (before propagating) ---
        F = np.array([
            [1.0, 0.0, -v * dt * math.sin(th)],
            [0.0, 1.0,  v * dt * math.cos(th)],
            [0.0, 0.0,  1.0],
        ])
        # --- 2. Prediction: unicycle motion model (dead reckoning) ---
        self.x[0, 0] += v * math.cos(th) * dt
        self.x[1, 0] += v * math.sin(th) * dt
        self.x[2, 0] = normalize_angle(th + w * dt)
        self.P = F @ self.P @ F.T + self.Qc * dt

    def update(self, z):
        H, R = self.H, self.R
        # --- 4. Innovation, wrapped (pi vs -pi must give 0, not 2*pi) ---
        y = np.array([[z]]) - H @ self.x
        y[0, 0] = normalize_angle(y[0, 0])
        # --- 5. Kalman gain & update ---
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2, 0] = normalize_angle(self.x[2, 0])
        # Joseph form: stays symmetric positive-definite (slide uses P -= K H P)
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def publish(self, x, P, stamp):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = stamp.to_msg()
        msg.header.frame_id = 'odom'
        msg.pose.pose.position.x = float(x[0, 0])
        msg.pose.pose.position.y = float(x[1, 0])
        th = float(x[2, 0])
        msg.pose.pose.orientation.z = math.sin(th / 2.0)
        msg.pose.pose.orientation.w = math.cos(th / 2.0)
        cov = np.zeros((6, 6))                       # [x y z roll pitch yaw]
        idx = [0, 1, 5]
        for i in range(3):
            for j in range(3):
                cov[idx[i], idx[j]] = P[i, j]
        msg.pose.covariance = cov.flatten().tolist()
        self.pose_pub.publish(msg)

        ps = PoseStamped()
        ps.header = msg.header
        ps.pose = msg.pose.pose
        self.path.header.stamp = msg.header.stamp
        self.path.poses.append(ps)
        self.path.poses = self.path.poses[-2000:]
        self.path_pub.publish(self.path)

    def snapshot(self):
        with self.lock:
            return self.x.copy(), self.P.copy(), self.odom_pose


# ---------------- 7. Visualization (matplotlib, main thread) ----------------
def covariance_ellipse(P2, n_sigma=2.0, n=60):
    """Points of the n-sigma ellipse of a 2x2 covariance."""
    vals, vecs = np.linalg.eigh(P2)
    vals = np.clip(vals, 0.0, None)
    t = np.linspace(0, 2 * np.pi, n)
    circle = np.vstack((np.cos(t), np.sin(t)))
    return vecs @ np.diag(n_sigma * np.sqrt(vals)) @ circle


def run_plot(node):
    import matplotlib.pyplot as plt

    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title('EKF: odom + IMU   (red = 2-sigma x-y ellipse)')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_aspect('equal')
    ax.grid(True)
    est_line, = ax.plot([], [], 'b-', lw=1, label='EKF estimate')
    odom_line, = ax.plot([], [], 'g--', lw=1, label='raw /odom')
    robot, = ax.plot([], [], 'b-', lw=2)
    ell, = ax.plot([], [], 'r-', lw=1)
    ax.legend(loc='upper right')
    hist, ohist = [], []

    while rclpy.ok() and plt.fignum_exists(fig.number):
        x, P, op = node.snapshot()
        px, py, th = x[0, 0], x[1, 0], x[2, 0]
        hist.append((px, py))
        ohist.append(op)
        h = np.array(hist[-3000:])
        o = np.array(ohist[-3000:])
        est_line.set_data(h[:, 0], h[:, 1])
        odom_line.set_data(o[:, 0], o[:, 1])

        s = 0.12   # robot triangle
        tri = np.array([[s, 0], [-s / 2, s / 2], [-s / 2, -s / 2], [s, 0]]).T
        Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        tri = Rm @ tri + np.array([[px], [py]])
        robot.set_data(tri[0], tri[1])

        e = covariance_ellipse(P[:2, :2]) + np.array([[px], [py]])
        ell.set_data(e[0], e[1])

        span = max(1.5, np.abs(h).max() + 0.5, np.abs(e).max() + 0.2)
        ax.set_xlim(-span, span)
        ax.set_ylim(-span, span)
        plt.pause(0.1)


def main(args=None):
    rclpy.init(args=args)
    node = EkfOdomImu()

    def spin():
        try:
            rclpy.spin(node)
        except Exception:      # context shut down by Ctrl-C while waiting: just exit
            pass

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()
    try:
        if node.get_parameter('plot').value:
            run_plot(node)          # GUI must live on the main thread
        else:
            spin_thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
