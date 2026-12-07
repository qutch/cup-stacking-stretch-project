"""The 2-1 pyramid in one process: find_cup -> carry_to_stack -> place_cup, once per cup.

Each step used to be its own `ros2 run`, which cost 14-20 s per step in the sim before the
step could move anything: starting Python, importing OpenCV and ROS, connecting to the
driver's services, and waiting for the camera, TF and odometry again (on the robot also 2 s
looking for a sim clock). Three steps per cup made that about 45 s of each cup's ~3 minutes.
Here the steps run on one CupRobot node with one head camera (task.Task), so all of that
happens once.

Each step runs as it does on its own (same phases, same checks, same safe stops), with
STEP_SETTINGS replacing what the parameter file says. The run stops at the first step that
does not end DONE and says which cup to carry on from.

With pyramid_survey, the run first looks for every loose cup at once (FindCup.survey: the
default and SEARCH head poses, from where the robot starts) and remembers where they are
(odom). Each find_cup then drives straight to the remembered cup nearest the robot and
locks onto it (FindCup GOTO) instead of looking and searching again from the tape; a
remembered spot with no cup there falls back to the usual look and search.

    ros2 run stack_cups stack_pyramid --ros-args --params-file <config/robot.yaml>
    ros2 run stack_cups stack_pyramid --ros-args --params-file <file> -p pyramid_first_cup:=2
robot/run_stack_loop_robot.sh and sim/run_stack_loop.sh run it with their checks and logs.
Stop at any time: Ctrl+C, ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty, or the
robot's runstop button. Exit code 0 only if every cup was placed.
"""

import time

from stack_cups import params
from stack_cups import survey as SV

# What the pyramid needs from each step, whatever the parameter file says (the values the
# loop scripts used to pass to each step's own process): pick the cup up and exit after
# DONE; no Nav2 (the robot stays at the table); the cups start rim down, so no flip.
STEP_SETTINGS = {
    "find_cup": {"grasp": True, "hold_windows": False},
    "carry_to_stack": {"carry_steps": "find_tape,square,align"},
    "place_cup": {"place_flip": False},
}


class Pyramid:
    """Runs `steps` (Task classes, in order) once per cup on `robot` (started), sharing
    `camera`."""

    def __init__(self, robot, steps, camera, survey=False, square_once=False):
        self.robot = robot
        self.steps = steps
        self.camera = camera
        self.use_survey = survey
        # find_cup's SQUARE for the run's first cup only: every later find_cup starts
        # where place_cup left the base, square to the tape's edge from carry_to_stack.
        # There, at the table's end, the table edge fit swung between -5.6 and +6.8 deg
        # and SQUARE failed cup 2 (sim, far scene), after 20-43 s of turning.
        self.square_once = square_once
        self.first_cup = 1
        self.current = None  # the step running, or the last one run (see stop_after_ctrl_c)
        self.failed = None  # (cup, step name, phase) of the step that did not end DONE
        self.remembered = []  # odom xy of the loose cups the survey saw, not picked yet

    def log(self, text, error=False):
        # Two calls, not (error if ... else info)(text): rclpy's logger raises "Logger
        # severity cannot be changed between calls" when one line logs at two severities
        # (the robot's first failed step then ended with that instead of its reason)
        if error:
            self.robot.get_logger().error(text)
        else:
            self.robot.get_logger().info(text)

    def run(self, cups, first_cup=1):
        """Place cups first_cup..cups. True if every step ended DONE."""
        if not 1 <= first_cup <= cups:
            raise ValueError(f"pyramid_first_cup {first_cup} must be between 1 and "
                             f"pyramid_cups {cups}")
        t_all = (self.robot.now(), time.time())
        self.first_cup = first_cup
        if self.use_survey and not self.survey(first_cup, cups):
            return False
        for cup in range(first_cup, cups + 1):
            t_cup = (self.robot.now(), time.time())
            for step_class in self.steps:
                if not self.run_step(step_class, cup, cups):
                    return False
            self.log(f"[PYRAMID] cup {cup} of {cups} placed in {self.took(t_cup)}")
        self.log(f"[PYRAMID] PASS: cups {first_cup}-{cups} placed in {self.took(t_all)}")
        return True

    def survey(self, first_cup, cups):
        """Look for every loose cup once (the find_cup step's survey) and remember them.
        False only when stopped; a survey that fails otherwise leaves nothing remembered,
        and each find_cup looks and searches as before."""
        find = next((s for s in self.steps if s.name == "find_cup"), None)
        if find is None or not hasattr(find, "survey"):
            return True
        self.log(f"[PYRAMID] survey: looking for every loose cup before cup {first_cup}")
        t0 = (self.robot.now(), time.time())
        step = find(self.robot)
        self.current = step
        need = cups - first_cup + 1
        try:
            step.setup(self.camera, **STEP_SETTINGS.get("find_cup", {}))
            self.remembered = list(step.survey(need))
        except Exception as e:  # noqa: BLE001 - only a stop ends the run here
            self.remembered = []
            if type(e).__name__ == "StopRequested":
                step.safe_stop()
                step.phase = "STOPPED"
                self.failed = (first_cup, "survey", "STOPPED")
                self.log(f"[PYRAMID] STOPPED during the survey: {e}", error=True)
                return False
            self.log(f"[PYRAMID] the survey failed ({e}): finding each cup as before",
                     error=True)
            return True
        self.log(f"[PYRAMID] survey done in {self.took(t0)}: {len(self.remembered)} loose cups "
                 f"remembered for {need} to place"
                 + ("" if len(self.remembered) >= need else
                    "; the rest are looked for as before"))
        return True

    def run_step(self, step_class, cup, cups):
        name = step_class.name
        self.log(f"[PYRAMID] cup {cup} of {cups}: {name}")
        t0 = (self.robot.now(), time.time())
        step = step_class(self.robot)
        self.current = step
        hint = None
        settings = dict(STEP_SETTINGS.get(name, {}))
        if name == "find_cup" and self.square_once and cup > self.first_cup:
            settings["square_up"] = False
            self.log(f"[PYRAMID] cup {cup}: no SQUARE, the base is square to the tape's edge "
                     f"from carry_to_stack")
        try:
            step.setup(self.camera, **settings)
        except Exception as e:  # noqa: BLE001 - a bad parameter: stop like a failed step
            step.phase = "FAILED"
            step.safe_stop()
            self.log(f"[PYRAMID] {name} could not start: {e}", error=True)
        else:
            if name == "find_cup" and self.remembered:
                pose = self.robot.odom_pose()
                hint = SV.next_cup(self.remembered, pose[:2] if pose is not None else (0, 0))
                step.cup_hint = hint
                self.log(f"[PYRAMID] cup {cup}: going to the remembered cup at odom "
                         f"({hint[0]:+.3f}, {hint[1]:+.3f}) ({len(self.remembered)} left)")
            step.run()
        if name == "find_cup" and step.phase == "DONE" and self.remembered:
            # the cup now in the gripper is no longer on the table
            picked = getattr(step, "target_odom", None)
            self.remembered = SV.forget(self.remembered, picked if picked is not None else hint)
        if step.phase != "DONE":
            self.failed = (cup, name, step.phase)
            self.log(f"[PYRAMID] {step.phase} at cup {cup} of {cups}, {name}, after "
                     f"{self.took(t0)}. To carry on from this cup: "
                     f"-p pyramid_first_cup:={cup}", error=True)
            return False
        self.log(f"[PYRAMID] {name} done in {self.took(t0)}")
        return True

    def took(self, t0):
        return (f"{self.robot.now() - t0[0]:.1f} s (wall {time.time() - t0[1]:.1f} s)")

    def stop_after_ctrl_c(self):
        """Leave the robot stopped the way the interrupted step's own process did: its own
        safe_stop (carry_to_stack keeps squeezing the cup), or only the base stopped after
        a step that ended DONE (the driver's stop would loosen the grip on a held cup)."""
        step = self.current
        if step is not None and step.phase == "DONE":
            self.robot.drive(0.0)
        else:
            (step or self.robot).safe_stop()


def main():
    # Imported here so the tests can load this module without ROS
    import cv2

    from stack_cups.carry_to_stack import CarryToStack
    from stack_cups.cup_finder_controller import FindCup
    from stack_cups.head_camera import HeadCamera
    from stack_cups.place_cup_controller import PlaceCup
    from stack_cups.robot import CupRobot, exit_process

    robot = CupRobot()
    pyramid, done = None, False
    try:
        robot.start("stack_pyramid")
        cups = int(robot.param("pyramid_cups", params.PYRAMID["pyramid_cups"]))
        first = int(robot.param("pyramid_first_cup", params.PYRAMID["pyramid_first_cup"]))
        survey = bool(robot.param("pyramid_survey", params.PYRAMID["pyramid_survey"]))
        square_once = bool(robot.param("pyramid_square_once",
                                       params.PYRAMID["pyramid_square_once"]))
        pyramid = Pyramid(robot, (FindCup, CarryToStack, PlaceCup), HeadCamera(robot),
                          survey=survey, square_once=square_once)
        done = pyramid.run(cups, first)
    except KeyboardInterrupt:
        if hasattr(robot, "cmd_vel_pub"):
            robot.get_logger().error("STOP: Ctrl+C")
            if pyramid is not None:
                pyramid.stop_after_ctrl_c()
            else:
                robot.safe_stop()
    except Exception as e:  # noqa: BLE001 - e.g. a bad pyramid_first_cup
        if hasattr(robot, "cmd_vel_pub"):
            robot.get_logger().error(f"[PYRAMID] FAILED: {e}")
            robot.safe_stop()
        else:
            raise
    finally:
        if hasattr(robot, "cmd_vel_pub"):
            if done:
                robot.safe_stop()  # as place_cup's own process ends: the cup is let go
            else:
                robot.drive(0.0)
        cv2.destroyAllWindows()
    exit_process(0 if done else 1)


if __name__ == "__main__":
    main()
