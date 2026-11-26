"""Standalone Part 1, independent of the pending mapper implementation."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('semantic_mapping'), 'config', 'params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=params),
        Node(package='semantic_mapping', executable='segmentation_node',
             name='segmentation_node', parameters=[LaunchConfiguration('params_file')], output='screen'),
    ])
