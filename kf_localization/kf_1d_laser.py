"""Part B (lab activity): 1-D localization of TurtleBot3 along x with a linear KF.

Prediction : wheel odometry. The odometry *displacement* since the last step is
             the control input:  x_k = x_{k-1} + (odom_x_k - odom_x_{k-1})
             P_k = P_{k-1} + Q                  (A = 1, B = 1)
Measurement: front laser range to a wall at known x:
             z = wall_x - (range + lidar_offset)     C = 1,  R = sigma_laser^2

Differences from the slide code (and why):
  * Q is added in the prediction (slide has "+ Q" commented out). With Q = 0, P -> 0,
    K -> 0 and after a few seconds the filter ignores the laser completely.
  * The estimate is propagated from the previous estimate. The slide overwrites
    x_robot with /odom pose every callback, so the filter has no memory.
  * Front distance uses a symmetric cone around index 0 (ranges[-5:] + ranges[:5]);
    ranges[0:10] only looks 0..+9 deg to the left. inf / nan / out-of-range rays dropped.
  * wall_x is the Jazzy dqn_stage1 world (inner wall face at 2.425 - 0.075 = 2.35 m),
    not the 1.9 m of the older ROS 1 world on the slide.

Publishes /filtered_pos (Float64MultiArray):
  data[0] = KF estimate, data[1] = laser-only x, data[2] = raw odom x, data[3] = sigma,
  data[4] = sim time [s] of the /odom or /scan message that produced this sample
"""
import math

from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray


class Kf1dLaser(Node):

    def __init__(self):
        super().__init__('kf_1d_laser')

        self.declare_parameter('wall_x', 2.35)          # x of the front wall's inner face [m]
        self.declare_parameter('lidar_offset', -0.032)  # base_scan x in base_footprint [m]
        self.declare_parameter('cone_half_rays', 5)     # rays each side of straight ahead
        self.declare_parameter('added_noise_std', 0.3)  # lab injects N(0, 0.3) on the range
        self.declare_parameter('q', 1e-4)               # odom process noise per step [m^2]
        self.declare_parameter('r', 0.09)               # laser variance = 0.3^2 [m^2]
        self.declare_parameter('p0', 0.1)

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.wall_x = gp('wall_x')
        self.lidar_offset = gp('lidar_offset')
        self.half = int(gp('cone_half_rays'))
        self.noise_std = gp('added_noise_std')

        # Matrix form kept (1x1) so it reads like the general KF equations
        self.A = np.array([[1.0]])
        self.C = np.array([[1.0]])
        self.Q = np.array([[gp('q')]])
        self.R = np.array([[gp('r')]])
        self.P = np.array([[gp('p0')]])
        self.x = np.array([[0.0]])     # robot starts at the arena centre

        self.prev_odom_x = None
        self.odom_x = 0.0
        self.laser_x = float('nan')
        self.rng = np.random.default_rng()

        self.create_subscription(Odometry, '/odom', self.odometry_received, 10)
        self.create_subscription(LaserScan, '/scan', self.laser_ray_received,
                                 qos_profile_sensor_data)
        self.pub = self.create_publisher(Float64MultiArray, '/filtered_pos', 10)
        self.get_logger().info(
            f'1-D KF started: wall_x={self.wall_x} m, R={self.R[0, 0]}, Q={self.Q[0, 0]}')

    # ---------- PREDICT: odometry ----------
    def odometry_received(self, msg):
        ox = msg.pose.pose.position.x
        self.odom_x = ox
        if self.prev_odom_x is None:
            self.prev_odom_x = ox
            return
        u = ox - self.prev_odom_x                 # displacement since last odom msg
        self.prev_odom_x = ox

        self.x = self.A @ self.x + u              # B = 1
        self.P = self.A @ self.P @ self.A.T + self.Q
        self.publish(msg.header.stamp)

    # ---------- UPDATE: laser ----------
    def laser_ray_received(self, msg):
        n = len(msg.ranges)
        idx = list(range(n - self.half, n)) + list(range(0, self.half + 1))
        rays = [msg.ranges[i] for i in idx
                if math.isfinite(msg.ranges[i])
                and msg.range_min <= msg.ranges[i] <= msg.range_max]
        if not rays:
            return                                # wall out of range: predict only
        front = min(rays)
        if self.noise_std > 0.0:
            front = self.rng.normal(front, self.noise_std)

        # Valid only if the robot drives straight along +x with yaw ~ 0
        z = np.array([[self.wall_x - (front + self.lidar_offset)]])
        self.laser_x = float(z[0, 0])

        S = self.C @ self.P @ self.C.T + self.R
        K = self.P @ self.C.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + K @ (z - self.C @ self.x)
        I_KC = np.eye(1) - K @ self.C
        self.P = I_KC @ self.P @ I_KC.T + K @ self.R @ K.T   # Joseph form
        self.publish(msg.header.stamp)

    def publish(self, stamp):
        out = Float64MultiArray()
        out.data = [float(self.x[0, 0]), self.laser_x, float(self.odom_x),
                    float(math.sqrt(self.P[0, 0])), stamp.sec + stamp.nanosec * 1e-9]
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = Kf1dLaser()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
