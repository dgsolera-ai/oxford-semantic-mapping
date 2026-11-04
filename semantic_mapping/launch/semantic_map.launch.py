"""Lanza el sistema completo: segmentación + mapa semántico.

rko_lio y la reproducción de la rosbag se lanzan desde scripts/run.sh.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('semantic_mapping'),
                          'config', 'params.yaml')
    return LaunchDescription([
        Node(package='semantic_mapping', executable='segmentation_node',
             name='segmentation_node', parameters=[params], output='screen'),
        Node(package='semantic_mapping', executable='semantic_mapper_node',
             name='semantic_mapper_node', parameters=[params], output='screen'),
    ])
