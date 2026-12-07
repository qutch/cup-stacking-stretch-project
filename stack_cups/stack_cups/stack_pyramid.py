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

    ros2 run stack_cups stack_pyramid --ros-args --params-file <config/robot.yaml>
    ros2 run stack_cups stack_pyramid --ros-args --params-file <file> -p pyramid_first_cup:=2
robot/run_stack_loop_robot.sh and sim/run_stack_loop.sh run it with their checks and logs.
Stop at any time: Ctrl+C, ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty, or the
robot's runstop button. Exit code 0 only if every cup was placed.
"""

import time

from stack_cups import params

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

    def __init__(self, robot, steps, camera):
        self.robot = robot
        self.steps = steps
        self.camera = camera
        self.current = None  # the step running, or the last one run (see stop_after_ctrl_c)
        self.failed = None  # (cup, step name, phase) of the step that did not end DONE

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
        for cup in range(first_cup, cups + 1):
            t_cup = (self.robot.now(), time.time())
            for step_class in self.steps:
                if not self.run_step(step_class, cup, cups):
                    return False
            self.log(f"[PYRAMID] cup {cup} of {cups} placed in {self.took(t_cup)}")
        self.log(f"[PYRAMID] PASS: cups {first_cup}-{cups} placed in {self.took(t_all)}")
        return True

    def run_step(self, step_class, cup, cups):
        name = step_class.name
        self.log(f"[PYRAMID] cup {cup} of {cups}: {name}")
        t0 = (self.robot.now(), time.time())
        step = step_class(self.robot)
        self.current = step
        try:
            step.setup(self.camera, **STEP_SETTINGS.get(name, {}))
        except Exception as e:  # noqa: BLE001 - a bad parameter: stop like a failed step
            step.phase = "FAILED"
            step.safe_stop()
            self.log(f"[PYRAMID] {name} could not start: {e}", error=True)
        else:
            step.run()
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
        pyramid = Pyramid(robot, (FindCup, CarryToStack, PlaceCup), HeadCamera(robot))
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
