"""Task: a pyramid step running on a shared robot node (no ROS needed)."""

import pytest

from stack_cups.task import apply_overrides, Task


class FakeLogger:
    def __init__(self, name):
        self.name = name

    def get_child(self, name):
        return FakeLogger(f"{self.name}.{name}")


class FakeRobot:
    def __init__(self, name="stack_pyramid"):
        self.name = name
        self.on_idle = None
        self.moves = []
        self.stopped = 0

    def get_name(self):
        return self.name

    def get_logger(self):
        return FakeLogger(self.name)

    def move(self, pose):
        self.moves.append(pose)

    def safe_stop(self):
        self.stopped += 1


class Step(Task):
    name = "find_cup"

    def __init__(self, robot):
        super().__init__(robot)
        self.phase = "START"

    def go(self):
        self.move({"joint_lift": 0.5})


class KeepsGrip(Task):
    name = "carry_to_stack"

    def safe_stop(self):
        self.kept_grip = True


def test_step_uses_the_robots_methods():
    robot = FakeRobot()
    Step(robot).go()
    assert robot.moves == [{"joint_lift": 0.5}]


def test_step_attributes_stay_on_the_step():
    robot = FakeRobot()
    step = Step(robot)
    step.cfg = {"a": 1}
    assert step.phase == "START" and step.cfg == {"a": 1}
    assert not hasattr(robot, "phase") and not hasattr(robot, "cfg")


def test_two_steps_on_one_robot_do_not_share_state():
    robot = FakeRobot()
    first, second = Step(robot), Step(robot)
    first.phase = "DONE"
    assert second.phase == "START"


def test_on_idle_is_set_on_the_robot():
    """CupRobot._idle reads robot.on_idle; find_cup sets it to keep its windows alive."""
    robot = FakeRobot()
    step = Step(robot)
    step.on_idle = print
    assert robot.on_idle is print
    assert step.on_idle is print


def test_robot_values_set_later_are_seen():
    """close_gripper sets robot.grip_effort_base after the step was made."""
    robot = FakeRobot()
    step = Step(robot)
    assert getattr(step, "grip_effort_base", None) is None
    robot.grip_effort_base = -3.0
    assert step.grip_effort_base == -3.0


def test_missing_attribute_raises():
    with pytest.raises(AttributeError):
        Step(FakeRobot()).no_such_thing


def test_step_method_overrides_the_robots():
    robot = FakeRobot()
    step = KeepsGrip(robot)
    step.safe_stop()
    assert step.kept_grip and robot.stopped == 0


def test_logger_is_named_after_the_step_on_a_shared_node():
    assert Step(FakeRobot("stack_pyramid")).get_logger().name == "stack_pyramid.find_cup"
    assert Step(FakeRobot("find_cup")).get_logger().name == "find_cup"


def test_apply_overrides():
    cfg = {"grasp": False, "steps": "all"}
    assert apply_overrides(cfg, {"grasp": True}) == {"grasp": True, "steps": "all"}
    assert cfg["grasp"] is False
    with pytest.raises(KeyError, match="grsap"):
        apply_overrides(cfg, {"grsap": True})


def test_the_carrys_taped_area_reaches_the_next_cups_find_cup():
    """carry_to_stack sets tape_odom; find_cup, a new step on the same robot, reads it."""
    robot = FakeRobot()
    carry, find = Step(robot), Step(robot)
    assert getattr(find, "tape_odom", None) is None
    carry.tape_odom = "corners"
    assert robot.tape_odom == "corners" and find.tape_odom == "corners"
