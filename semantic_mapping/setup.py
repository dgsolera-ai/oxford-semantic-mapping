from glob import glob
from setuptools import find_packages, setup

package_name = 'semantic_mapping'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Dennis García Solera',
    maintainer_email='dennisgarciasolera23@gmail.com',
    description='Mapa semántico 3D con ROS 2 y el Oxford Spires Dataset',
    license='MIT',
    entry_points={
        'console_scripts': [
            'segmentation_node = semantic_mapping.segmentation_node:main',
            'semantic_mapper_node = semantic_mapping.semantic_mapper_node:main',
        ],
    },
)
