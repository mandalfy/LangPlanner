"""
Launch file for Blocks World Gazebo simulation.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Get package directory
    pkg_dir = get_package_share_directory('langplanner_gazebo')
    
    # World file path
    world_file = os.path.join(pkg_dir, 'worlds', 'blocks_world.world')
    
    # Gazebo launch arguments
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    
    # Declare launch arguments
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock if true'
    )
    
    # Start Gazebo server
    gazebo_server = ExecuteProcess(
        cmd=['gzserver', '--verbose', world_file, '-s', 'libgazebo_ros_init.so'],
        output='screen'
    )
    
    # Start Gazebo client (GUI)
    gazebo_client = ExecuteProcess(
        cmd=['gzclient'],
        output='screen'
    )
    
    # Block spawner node (optional - blocks are in world file)
    # block_spawner = Node(
    #     package='langplanner_gazebo',
    #     executable='block_spawner',
    #     name='block_spawner',
    #     output='screen',
    #     parameters=[{'use_sim_time': use_sim_time}]
    # )
    
    return LaunchDescription([
        declare_use_sim_time,
        gazebo_server,
        gazebo_client,
        # block_spawner,
    ])
