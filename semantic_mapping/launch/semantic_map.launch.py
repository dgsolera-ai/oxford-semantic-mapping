"""Lanza el sistema semántico: segmentación (Parte 1) + mapa 3D (Parte 3) + RViz.

rko_lio y la reproducción de la rosbag se lanzan desde scripts/run.sh.

Ejemplo:
  ros2 launch semantic_mapping semantic_map.launch.py \
      model:=data/models/segformer-b0-cityscapes local_files_only:=true \
      calibration_dir:=$PWD/data/calibration rviz:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('semantic_mapping')
    arg = LaunchConfiguration
    args = [
        DeclareLaunchArgument('params_file', default_value=os.path.join(share, 'config', 'params.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('model', default_value='nvidia/segformer-b0-finetuned-cityscapes-1024-1024',
                              description='Checkpoint de HuggingFace o carpeta local con los pesos'),
        DeclareLaunchArgument('local_files_only', default_value='false'),
        DeclareLaunchArgument('device', default_value='cuda', description='cuda o cpu'),
        DeclareLaunchArgument('calibration_dir', default_value='data/calibration'),
        DeclareLaunchArgument('save_path', default_value='outputs/semantic_map.ply'),
        DeclareLaunchArgument('segmentation', default_value='true',
                              description='false para usar un nodo de segmentación lanzado aparte'),
        DeclareLaunchArgument('rviz', default_value='true'),
    ]
    use_sim_time = ParameterValue(arg('use_sim_time'), value_type=bool)

    segmentation = Node(
        package='semantic_mapping', executable='segmentation_node', name='segmentation_node',
        parameters=[arg('params_file'), {
            'use_sim_time': use_sim_time,
            'model': ParameterValue(arg('model'), value_type=str),
            'local_files_only': ParameterValue(arg('local_files_only'), value_type=bool),
            'device': ParameterValue(arg('device'), value_type=str),
        }],
        condition=IfCondition(arg('segmentation')), output='screen')

    mapper = Node(
        package='semantic_mapping', executable='semantic_mapper_node', name='semantic_mapper_node',
        parameters=[arg('params_file'), {
            'use_sim_time': use_sim_time,
            'calibration_dir': ParameterValue(arg('calibration_dir'), value_type=str),
            'save_path': ParameterValue(arg('save_path'), value_type=str),
        }],
        output='screen')

    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz2',
        arguments=['-d', os.path.join(share, 'config', 'semantic_map.rviz')],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(arg('rviz')), output='log')

    return LaunchDescription(args + [segmentation, mapper, rviz])
