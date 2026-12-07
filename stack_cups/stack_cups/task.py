"""Task: one step of the pyramid run on a CupRobot node it shares with the other steps.

A process can create only one HelloNode (HelloNode.main calls rclpy.init()), so the
steps (find_cup, carry_to_stack, place_cup) are not nodes themselves. Each one runs on
a started CupRobot, and stack_pyramid runs all three, cup after cup, on one node: no new
process, imports, driver connections and camera, TF and odometry waits for every step.
"""

# Attributes a step sets on the robot, not on itself: on_idle (the robot's own code reads
# it) and tape_odom (carry_to_stack's last look at the taped area in odom: corners,
# center, z; for the next cup's find_cup and carry: steps of one run share the robot)
ROBOT_ATTRS = frozenset({"on_idle", "tape_odom"})


class Task:
    """A step that runs on `robot`, a started CupRobot.

    The step reads anything it does not have itself from the robot (self.move,
    self.turn_by, self.now, self.get_parameter, ...), so its code reads as if it were the
    node. Attributes it sets stay on the step, except ROBOT_ATTRS. Where ROS needs the
    node object itself (HeadCamera, Nav2's ActionClient), pass self.robot, not self.

    A method the step defines is the step's alone: the robot's code never calls it. That
    is what CarryToStack.safe_stop relies on (it stops without letting go of the cup,
    and CupRobot never calls safe_stop itself)."""

    name = "task"  # the step's name, as in `ros2 run stack_cups <name>`

    def __init__(self, robot):
        object.__setattr__(self, "robot", robot)

    def __getattr__(self, name):
        # Python calls this only for names the step does not have
        if name == "robot":  # not set up yet (e.g. copy): do not recurse
            raise AttributeError(name)
        return getattr(self.robot, name)

    def __setattr__(self, name, value):
        if name in ROBOT_ATTRS:
            setattr(self.robot, name, value)
        else:
            object.__setattr__(self, name, value)

    def get_logger(self):
        """The robot's logger; a child named after the step when the node has another
        name (stack_pyramid), so each line says which step wrote it."""
        logger = self.robot.get_logger()
        if self.robot.get_name() != self.name:
            return logger.get_child(self.name)
        return logger


def apply_overrides(cfg, overrides):
    """cfg with `overrides` replacing its values; an unknown name raises KeyError (a
    typo would otherwise be silently ignored)."""
    unknown = sorted(set(overrides) - set(cfg))
    if unknown:
        raise KeyError(f"unknown parameters {unknown}")
    return {**cfg, **overrides}
