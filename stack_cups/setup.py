import os
from glob import glob

from setuptools import find_packages, setup

package_name = "stack_cups"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "maps"), glob("maps/*.yaml") + glob("maps/*.pgm")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="crosbys",
    maintainer_email="crosbys@todo.todo",
    description="TODO: Package description",
    license="TODO: License declaration",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "find_cup = stack_cups.cup_finder_controller:main",
            "carry_to_stack = stack_cups.carry_to_stack:main",
            "place_cup = stack_cups.place_cup_controller:main",
            "stack_pyramid = stack_cups.stack_pyramid:main",
            "check_interfaces = stack_cups.check_interfaces:main",
            "sim_scene = stack_cups.sim_scene:main",
        ],
    },
)
