from setuptools import find_packages, setup

package_name = 'perception_ros2'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Harish Deepak',
    maintainer_email='harish.deepak.c@gmail.com',
    description='ROS2 perception pipeline for cube detection',
    license='MIT',
    entry_points={
        'console_scripts': [
            'perception_node = perception_ros2.perception_node:main',
            'mock_perception_node = perception_ros2.mock_perception_node:main',
        ],
    },
)
