"""sign_robot.launch.py – starts the whole recognition-to-velocity pipeline.

    camera_node --/image_raw--> sign_detector --/sign_detection--> behaviour_node --/cmd_vel-->

All three nodes read config/params.yaml. The micro-ROS agent for the UNO R4 is
started separately (it owns the serial port and is often restarted on its own):
    ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyACM0

Launch arguments:
    source:=<url-or-index>  override the camera source from params.yaml
                            (empty = use params.yaml, i.e. the ESP32-CAM)
    turtlesim:=true         also start turtlesim, driven by /cmd_vel, so every
                            command is visible on screen without the board

Examples:
    ros2 launch sign_robot sign_robot.launch.py
    ros2 launch sign_robot sign_robot.launch.py turtlesim:=true
    ros2 launch sign_robot sign_robot.launch.py source:=http://192.168.1.201:81/stream
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _camera_node(context: LaunchContext, params_file: str):
    """camera_node, with `source` overridden only when the launch arg is non-empty."""
    params = [params_file]
    source = LaunchConfiguration('source').perform(context).strip()
    if source:
        # Passed as a Python str, so "0" stays the string the node declares.
        params.append({'source': source})
    return [Node(package='sign_robot', executable='camera_node', name='camera_node',
                 parameters=params, output='screen')]


def generate_launch_description() -> LaunchDescription:
    params_file = os.path.join(get_package_share_directory('sign_robot'), 'config', 'params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'source', default_value='',
            description='Camera source (URL or webcam index); empty = params.yaml (ESP32-CAM)'),
        DeclareLaunchArgument(
            'turtlesim', default_value='false',
            description='Also start turtlesim driven by /cmd_vel'),

        OpaqueFunction(function=_camera_node, args=[params_file]),
        Node(package='sign_robot', executable='sign_detector', name='sign_detector',
             parameters=[params_file], output='screen'),
        Node(package='sign_robot', executable='behaviour_node', name='behaviour_node',
             parameters=[params_file], output='screen'),

        # Step 9 (Nice): the turtle listens on /turtle1/cmd_vel; remap it to
        # /cmd_vel so it moves exactly as the robot would.
        Node(package='turtlesim', executable='turtlesim_node', name='turtlesim',
             remappings=[('/turtle1/cmd_vel', '/cmd_vel')], output='screen',
             condition=IfCondition(LaunchConfiguration('turtlesim'))),
    ])
