from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'motion_ros2'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Harish Deepak',
    maintainer_email='harish.deepak.c@gmail.com',
    description='ROS2 motion FSM for cube stacking with MoveIt2',
    license='MIT',
    entry_points={
        'console_scripts': [
            'stacking_node = motion_ros2.stacking_node:main',
        ],
    },
)
