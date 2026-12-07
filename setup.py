import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'kf_localization'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.world')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='omar-desoky',
    maintainer_email='125360162+desoky5@users.noreply.github.com',
    description='Lab 7: EKF odom+IMU fusion and 1-D laser Kalman filter on TurtleBot3',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'ekf_odom_imu = kf_localization.ekf_odom_imu:main',
            'kf_1d_laser = kf_localization.kf_1d_laser:main',
            'kf_1d_plot = kf_localization.kf_1d_plot:main',
        ],
    },
)
