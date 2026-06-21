from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'manip_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.world')),
        (os.path.join('share', package_name, 'meshes'), glob('meshes/*.dae')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Harish Deepak',
    maintainer_email='harish.deepak.c@gmail.com',
    description='Bringup package for manipulation demo',
    license='MIT',
    entry_points={
        'console_scripts': [
            'spawn_cubes = manip_bringup.spawn_cubes:main',
        ],
    },
)
