"""stack_pyramid's loop: steps in order on one robot, stop at the first failure (no ROS)."""

import inspect

import pytest

from stack_cups.stack_pyramid import Pyramid, STEP_SETTINGS
from stack_cups.task import Task


class FakeLogger:
    """Like rclpy's logger: one line of code must always log at the same severity, or it
    raises ValueError("Logger severity cannot be changed between calls.")."""

    sites = {}  # (file, line) of the caller -> severity, for every logger like rclpy's

    def __init__(self, lines):
        self.lines = lines

    def _check(self, severity):
        caller = inspect.stack()[2]
        site = (caller.filename, caller.lineno)
        if self.sites.setdefault(site, severity) != severity:
            raise ValueError("Logger severity cannot be changed between calls.")

    def info(self, text):
        self._check("info")
        self.lines.append(text)

    def error(self, text):
        self._check("error")
        self.lines.append("ERROR " + text)


class FakeRobot:
    def __init__(self):
        self.lines, self.ran, self.stops, self.drives = [], [], 0, []
        self.fail = set()  # (cup number, step name) that end FAILED
        self.bad_setup = set()  # step names whose setup raises
        self.cup = 0

    def get_logger(self):
        return FakeLogger(self.lines)

    def get_name(self):
        return "stack_pyramid"

    def now(self):
        return 0.0

    def safe_stop(self):
        self.stops += 1

    def drive(self, v):
        self.drives.append(v)


def make_step(step_name):
    class Step(Task):
        name = step_name

        def __init__(self, robot):
            super().__init__(robot)
            self.phase = "START"

        def setup(self, camera=None, **overrides):
            if self.name in self.robot.bad_setup:
                raise KeyError("unknown parameters ['x']")
            self.camera, self.overrides = camera, overrides

        def run(self):
            if self.name == "find_cup":
                self.robot.cup += 1
            self.robot.ran.append((self.robot.cup, self.name, self.camera, self.overrides))
            self.phase = "FAILED" if (self.robot.cup, self.name) in self.robot.fail else "DONE"
    return Step


STEPS = tuple(make_step(n) for n in ("find_cup", "carry_to_stack", "place_cup"))


def test_runs_every_step_for_every_cup_in_order_with_one_camera():
    robot = FakeRobot()
    assert Pyramid(robot, STEPS, camera="cam").run(3) is True
    assert [(c, n) for c, n, _, _ in robot.ran] == [
        (cup, n) for cup in (1, 2, 3) for n in ("find_cup", "carry_to_stack", "place_cup")]
    assert all(cam == "cam" for _, _, cam, _ in robot.ran)
    assert any("PASS: cups 1-3 placed" in line for line in robot.lines)


def test_each_step_gets_the_pyramid_settings():
    robot = FakeRobot()
    Pyramid(robot, STEPS, camera=None).run(1)
    assert {n: o for _, n, _, o in robot.ran} == STEP_SETTINGS
    assert STEP_SETTINGS["find_cup"]["grasp"] is True
    assert STEP_SETTINGS["place_cup"]["place_flip"] is False


def test_stops_at_the_first_failure_and_says_where_to_carry_on():
    robot = FakeRobot()
    robot.fail = {(2, "carry_to_stack")}
    pyramid = Pyramid(robot, STEPS, camera=None)
    assert pyramid.run(3) is False
    assert [(c, n) for c, n, _, _ in robot.ran][-1] == (2, "carry_to_stack")
    assert len(robot.ran) == 5
    assert pyramid.failed == (2, "carry_to_stack", "FAILED")
    assert any("pyramid_first_cup:=2" in line for line in robot.lines)


def test_first_cup_skips_the_cups_already_placed():
    robot = FakeRobot()
    assert Pyramid(robot, STEPS, camera=None).run(3, first_cup=3) is True
    assert len(robot.ran) == 3
    assert any("PASS: cups 3-3 placed" in line for line in robot.lines)


@pytest.mark.parametrize("first", [0, 4])
def test_first_cup_out_of_range_moves_nothing(first):
    robot = FakeRobot()
    with pytest.raises(ValueError):
        Pyramid(robot, STEPS, camera=None).run(3, first_cup=first)
    assert robot.ran == []


def test_a_step_that_cannot_start_stops_the_robot_and_the_run():
    robot = FakeRobot()
    robot.bad_setup = {"carry_to_stack"}
    pyramid = Pyramid(robot, STEPS, camera=None)
    assert pyramid.run(3) is False
    assert pyramid.failed == (1, "carry_to_stack", "FAILED")
    assert robot.stops == 1 and len(robot.ran) == 1


def test_ctrl_c_after_a_step_ended_done_only_stops_the_base():
    """find_cup DONE holds the cup: the driver's stop would loosen the grip."""
    robot = FakeRobot()
    pyramid = Pyramid(robot, STEPS, camera=None)
    pyramid.current = STEPS[0](robot)
    pyramid.current.phase = "DONE"
    pyramid.stop_after_ctrl_c()
    assert robot.drives == [0.0] and robot.stops == 0


def test_ctrl_c_during_a_step_uses_that_steps_safe_stop():
    class KeepsGrip(STEPS[1]):
        def safe_stop(self):
            self.robot.kept_grip = True

    robot = FakeRobot()
    pyramid = Pyramid(robot, STEPS, camera=None)
    pyramid.current = KeepsGrip(robot)
    pyramid.stop_after_ctrl_c()
    assert robot.kept_grip and robot.stops == 0


def test_ctrl_c_before_any_step_stops_the_robot():
    robot = FakeRobot()
    Pyramid(robot, STEPS, camera=None).stop_after_ctrl_c()
    assert robot.stops == 1
