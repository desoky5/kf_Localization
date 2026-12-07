"""Part A: TurtleBot3 burger in dqn_stage1 + EKF (odom + IMU yaw) node."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim = os.path.join(get_package_share_directory('kf_localization'), 'launch', 'sim.launch.py')
    plot = LaunchConfiguration('plot')
    return LaunchDescription([
        DeclareLaunchArgument('plot', default_value='true'),
        DeclareLaunchArgument('gui', default_value='true'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(sim),
                                 launch_arguments={'gui': LaunchConfiguration('gui')}.items()),
        Node(package='kf_localization', executable='ekf_odom_imu', output='screen',
             parameters=[{'use_sim_time': True, 'plot': plot}]),
    ])
