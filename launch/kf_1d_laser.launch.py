"""Part B: TurtleBot3 burger in dqn_stage1 + 1-D laser KF + full-history plot.

plot:=true     full-run matplotlib plot (saved to ~/kf_plots on close)
rqt_plot:=true optional scrolling rqt_plot as well
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim = os.path.join(get_package_share_directory('kf_localization'), 'launch', 'sim.launch.py')
    return LaunchDescription([
        DeclareLaunchArgument('plot', default_value='true'),
        DeclareLaunchArgument('rqt_plot', default_value='false'),
        DeclareLaunchArgument('gui', default_value='true'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(sim),
                                 launch_arguments={'gui': LaunchConfiguration('gui')}.items()),
        Node(package='kf_localization', executable='kf_1d_laser', output='screen',
             parameters=[{'use_sim_time': True}]),
        Node(package='kf_localization', executable='kf_1d_plot', output='screen',
             parameters=[{'use_sim_time': True}],
             condition=IfCondition(LaunchConfiguration('plot'))),
        ExecuteProcess(
            cmd=['ros2', 'run', 'rqt_plot', 'rqt_plot',
                 '/filtered_pos/data[0]', '/filtered_pos/data[1]', '/filtered_pos/data[2]'],
            condition=IfCondition(LaunchConfiguration('rqt_plot'))),
    ])
