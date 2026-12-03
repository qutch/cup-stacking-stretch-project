"""Place one held upright cup into the next open pyramid position.

    ros2 launch stack_cups place_cup.launch.py config:=sim
    ros2 launch stack_cups place_cup.launch.py config:=robot
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def config_path(config):
    if config.endswith(".yaml"):
        return config
    return os.path.join(get_package_share_directory("stack_cups"), "config", f"{config}.yaml")


def _node(context):
    path = config_path(LaunchConfiguration("config").perform(context))
    if not os.path.exists(path):
        raise FileNotFoundError(f"no parameter file {path}: use config:=sim, config:=robot "
                                "or a path to a .yaml file")
    return [Node(package="stack_cups", executable="place_cup", name="place_cup",
                 output="screen", emulate_tty=True, parameters=[path])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config", description="sim, robot, or a .yaml path"),
        OpaqueFunction(function=_node),
    ])
