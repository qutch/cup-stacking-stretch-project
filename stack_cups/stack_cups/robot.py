"""CupRobot: the starter code's HelloNode plus the few things our tasks need on top.

HelloNode (hello_helpers, used by the course starter's move_robot.py) gives us
move_to_pose, mode switching, stop/stow, tf2_buffer and joint_state. This layer adds:
  - move(): move_to_pose with a timeout that raises if the move is invalid, rejected
    or does not reach its target (move_to_pose itself only logs, and a blocking call
    can wait forever). If something stops a joint (the gripper against a cup), it
    raises JointBlocked.
  - move_joint_precise(): the unpatched sim reports a joint move done once it is within
    5 cm, so re-command until the joint is within `tol`. With the sim patches
    (sim/patches) and on the real robot one move is enough. A blocked joint is never
    re-commanded past its target: that shoves whatever blocks it.
  - drive_by() / turn_by(): move the base an exact distance or turn it by an exact
    angle in navigation mode, steered by /odom. The same code works on the sim and the
    robot (the unpatched sim's driver cannot do base position moves).
  - Safety (roadmap 0.6): a stop from any of
      * Ctrl+C in the node's terminal,
      * ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty,
      * the robot's runstop button (/is_runstopped),
    sets the base speed to 0 at once, cancels the arm move in progress, calls the
    driver's /stop_the_robot, and makes every wait raise StopRequested. Base speeds and
    turn rates are capped at max_base_speed and max_turn_rate; joint moves can carry
    speed limits (max_joint_speed_*, with max_head_speed_rad and max_arm_speed_m for
    the head camera and the arm);
    confirm() pauses before a step when step_confirm is set.
Parameters: stack_cups/params.py (ROBOT), set per platform in config/*.yaml.

Time: every timeout, stall check and timing uses the node's ROS clock (now()). If the
sim publishes /clock, start() switches the node to sim time, so a sim that runs far
slower than real time (software rendering) does not trip timeouts. On the real robot
there is no /clock and this is wall time.

Usage (no rclpy.init(): HelloNode.main does it and starts its own spin thread):
    robot = CupRobot()
    robot.start("my_node")
    robot.enter_navigation_mode()
    robot.move({"joint_lift": 0.8})
    robot.drive_by(0.1, v_max=0.15, v_min=0.06, decel=0.1)
"""

import os
import sys
import threading
import time

import hello_helpers.hello_misc as hm
import numpy as np
import rclpy
import rclpy.signals
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.time import Time
from std_msgs.msg import Bool, Empty

from stack_cups import motion, params
from stack_cups.grip import CloseWatch
from stack_cups.perception import quat_to_mat


def exit_process(code):
    """Shut ROS down and end the process with exit `code`, skipping Python's own shutdown.

    HelloNode spins in a daemon thread that can still be inside the C++ executor while
    Python finalizes; that sometimes aborts the process ("terminate called without an
    active exception", exit code -6) after a run that succeeded, and a script running the
    steps one after another then stops as if the step had failed (seen in the sim)."""
    rclpy.try_shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


CMD_VEL_TOPIC = "/stretch/cmd_vel"
STOP_TOPIC = "/stack_cups/stop"
CONTINUE_TOPIC = "/stack_cups/continue"
RUNSTOP_TOPIC = "/is_runstopped"
# The current command is re-published at this rate, in REAL (wall) time, while in
# navigation mode. The sim driver times cmd_vel in wall time: if the last command is
# 0.5-1.5 s old it runs a "move the base by 0" position command that drives the base
# backward (measured 2026-11-22: ~70 cm in 20 s with a zero command every ~3 s; still
# with none at all; the sim patches fix that). A sim-time timer at <1% sim speed sends
# one every ~10 wall s. 10 Hz wall keeps every command fresh, so the driver always
# applies velocity 0.
CMD_VEL_HZ = 10.0
DRIVE_HZ = 20.0
# drive_by holds the starting heading: turn rate = -HEADING_GAIN * heading error, at most
# HEADING_MAX_W. Without it the sim base turned up to 3.5 deg in a 0.4 m drive at
# 0.3 m/s, which moves a cup 0.55 m to the side by ~3 cm along the arm line.
HEADING_GAIN = 2.0  # (rad/s) per rad
HEADING_MAX_W = 0.2  # rad/s
# Safety net if the clock stops (e.g. the sim froze): a wait gives up once the ROS clock
# has not moved for this much wall time. (Not a cap on total wall time: the sim can run
# at under 1% of real time, so a long move legitimately takes many wall minutes.)
CLOCK_STALL_S = 60.0
# Joints whose reported position cannot be compared with the command (gripper units
# differ, and a gripper closing on a cup stops short of its target on purpose)
GRIPPER_JOINTS = ("joint_gripper_finger_left", "joint_gripper_finger_right",
                  "gripper_aperture")
# The driver (stretch_core GripperCommandGroup) converts a gripper goal's position from
# finger units to the motor's percent, but passes its velocity and acceleration on to
# stretch_body unconverted, as the Dynamixel's own rad/s. Motor rad per finger unit:
# 2 x 0.171 m aperture per finger rad x 70 pct / 0.09 m (hello_helpers GripperConversion)
# = 266 pct, x 52.12 ticks per pct (stretch_gripper zero_t 5212, range_t from 0) x
# 2 pi / 4096 rad per tick = 21.3. The motor's default 4 rad/s is then ~0.19 finger units/s.
GRIPPER_MOTOR_RAD_PER_FINGER = 21.3
GRIPPER_ACCEL_PER_SPEED = 3.0  # acceleration = 3 x speed: full speed in ~0.33 s


WRIST_YAW = "joint_wrist_yaw"


class JointBlocked(RuntimeError):
    """A joint stopped short because something is in its way (e.g. the gripper against a
    cup). Reported by the patched sim server (sim/patches) as "<joint> blocked at ..."."""


class StopRequested(RuntimeError):
    """Someone asked the robot to stop (stop topic, runstop button or Ctrl+C)."""


def _cancel(handle):
    """Cancel an accepted goal; never raises (ROS may already be shutting down)."""
    try:
        handle.cancel_goal_async()
    except Exception:  # noqa: BLE001
        pass


def _cancel_when_accepted(future):
    """Cancel the goal of a pending send_goal future as soon as it is accepted."""
    def done(f):
        try:
            handle = f.result()
        except Exception:  # noqa: BLE001 - the send itself failed: nothing to cancel
            return
        if handle is not None and handle.accepted:
            _cancel(handle)
    future.add_done_callback(done)


class CupRobot(hm.HelloNode):
    def __init__(self):
        # HelloNode creates the actual ROS node in main(); see start()
        hm.HelloNode.__init__(self)
        self.cmd_v = 0.0
        self.cmd_w = 0.0  # rad/s, only drive_by's heading hold turns the base
        self.nav_active = False  # True: we stream cmd_vel (navigation mode, our base moves)
        self.driver_mode = None  # the mode we last switched the driver to
        self._odom = None
        self.odom_count = 0
        self.warned_abort = False
        self.stop_reason = None
        self._goal = None  # goal handle of the arm move in progress
        self._continue = threading.Event()
        self._stdin_reader = None
        self._pub_lock = threading.Lock()
        self.rcfg = dict(params.ROBOT)
        # Called from every wait loop; a node with OpenCV windows sets it to keep them
        # responsive (they freeze and the desktop offers "Force Quit" otherwise)
        self.on_idle = None
        self._clk_last, self._clk_wall = None, time.time()

    # ------------------------------------------------------------------ startup
    def start(self, name, odom_topic=None):
        """Create the node (HelloNode.main), then add /odom, cmd_vel streaming and the
        stop inputs."""
        self.main(name, name, wait_for_first_pointcloud=False)
        # rclpy's Ctrl+C handler shuts ROS down at once, so the base could no longer be
        # told to stop. Give Ctrl+C back to Python: it raises KeyboardInterrupt in our
        # code, which stops the robot (safe_stop) while ROS is still up.
        rclpy.signals.uninstall_signal_handlers()
        # HelloNode always subscribes to the full point cloud; we use the depth image
        # instead, and converting clouds we never read costs CPU
        self.destroy_subscription(self.point_cloud_subscriber)
        self.cb_group = ReentrantCallbackGroup()
        defaults = dict(params.ROBOT, **({"odom_topic": odom_topic} if odom_topic else {}))
        self.rcfg = {k: self.param(k, v) for k, v in defaults.items()}
        self.odom_topic = self.rcfg["odom_topic"]
        self.create_subscription(Odometry, self.odom_topic, self._on_odom, 10,
                                 callback_group=self.cb_group)
        self.cmd_vel_pub = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)
        self.create_subscription(Empty, STOP_TOPIC,
                                 lambda _: self.request_stop(f"{STOP_TOPIC} received"), 1,
                                 callback_group=self.cb_group)
        self.create_subscription(Bool, RUNSTOP_TOPIC, self._on_runstop, 1,
                                 callback_group=self.cb_group)
        self.create_subscription(Empty, CONTINUE_TOPIC, lambda _: self._continue.set(), 1,
                                 callback_group=self.cb_group)
        threading.Thread(target=self._stream_loop, daemon=True).start()
        self._use_sim_time_if_simulated()

    def _use_sim_time_if_simulated(self, wait_s=2.0):
        """Switch to sim time if something publishes /clock (the MuJoCo sim does; the
        real robot does not). Then wait for the first clock message."""
        if self.get_parameter("use_sim_time").value:
            sim = True
        else:
            t0 = time.time()
            while self.count_publishers("/clock") == 0 and time.time() - t0 < wait_s:
                time.sleep(0.1)
            sim = self.count_publishers("/clock") > 0
            if sim:
                self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        if sim:
            t0 = time.time()
            while self.now() == 0.0 and time.time() - t0 < 10.0:
                time.sleep(0.05)
            self.get_logger().info("using sim time from /clock")

    # ------------------------------------------------------------------ safety
    def request_stop(self, why):
        """Stop as soon as possible (any thread): base speed 0 now, cancel the arm move in
        progress, and make the main thread's next wait raise StopRequested."""
        if self.stop_reason is None:
            self.stop_reason = why
            self.get_logger().error(f"STOP: {why}")
        self.drive(0.0)
        goal = self._goal
        if goal is not None:
            goal.cancel_goal_async()

    def _on_runstop(self, msg):
        if msg.data:
            self.request_stop(f"the runstop is on ({RUNSTOP_TOPIC})")

    def check_stop(self):
        if self.stop_reason is not None:
            raise StopRequested(self.stop_reason)

    def safe_stop(self):
        """Leave the robot stopped: base speed 0, arm move cancelled, driver told to stop.
        Safe to call at any time, also while handling another error."""
        try:
            self.drive(0.0)
        except Exception:  # noqa: BLE001 - ROS may already be shutting down
            pass
        goal = self._goal
        if goal is not None:
            try:
                goal.cancel_goal_async()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.stop_the_robot()
        except Exception:  # noqa: BLE001
            pass

    def confirm(self, what):
        """With step_confirm, wait before a step until the operator presses Enter in this
        terminal or publishes CONTINUE_TOPIC (raises StopRequested on a stop)."""
        if not self.rcfg["step_confirm"]:
            return
        self._continue.clear()
        how = f"ros2 topic pub --once {CONTINUE_TOPIC} std_msgs/msg/Empty"
        if sys.stdin is not None and sys.stdin.isatty():
            how = "press Enter, or " + how
            if self._stdin_reader is None:
                self._stdin_reader = threading.Thread(target=self._read_stdin, daemon=True)
                self._stdin_reader.start()
        self.get_logger().warn(f"[STEP] next: {what}. To go on: {how}")
        while not self._continue.is_set():
            self._idle(0.05)

    def _read_stdin(self):
        for _ in sys.stdin:
            self._continue.set()

    # ------------------------------------------------------------------- waits
    def _idle(self, seconds):
        """Sleep a short wall time inside a wait loop, letting on_idle run. Every wait
        goes through here, so a stop request interrupts any of them."""
        self.check_stop()
        if self.on_idle is not None:
            self.on_idle()
        time.sleep(seconds)

    def clock_stalled(self):
        """True if the ROS clock has not advanced for CLOCK_STALL_S of wall time."""
        now, wall = self.now(), time.time()
        if now != self._clk_last:
            self._clk_last, self._clk_wall = now, wall
        return wall - self._clk_wall > CLOCK_STALL_S

    def now(self):
        """Seconds on the node's clock (sim time in the sim, wall time on the robot)."""
        return self.get_clock().now().nanoseconds * 1e-9

    def sleep(self, seconds):
        """Sleep `seconds` of ROS time (sim time in the sim, which can run far slower)."""
        t0 = self.now()
        while self.now() - t0 < seconds and not self.clock_stalled():
            self._idle(0.02)

    def wait_future(self, future, timeout):
        """Poll a future (the executor runs in HelloNode's thread) for up to `timeout`
        seconds of ROS time. None on timeout."""
        t0 = self.now()
        while not future.done():
            if self.now() - t0 > timeout or self.clock_stalled():
                return None
            self._idle(0.02)
        return future.result()

    def param(self, name, default):
        """Parameter value. HelloNode's node auto-declares parameters passed with -p, so
        only declare the ones that were not passed."""
        if self.has_parameter(name):
            value = self.get_parameter(name).value
            return default if value is None else value
        return self.declare_parameter(name, default).value

    # ------------------------------------------------------------------- joints
    def _speed_limited(self, pose):
        """The pose with (position, speed, acceleration) per joint if joint speed limits
        are set (max_joint_speed_m and _rad both > 0), else unchanged. The head and the
        arm use max_head_speed_rad and max_arm_speed_m instead when those are > 0."""
        return motion.speed_limited(pose, self.rcfg)

    def move(self, pose, timeout=30.0):
        """move_to_pose that raises RuntimeError unless every joint reaches its target.

        - Success: the server reports SUCCEEDED (the real driver, and the patched sim
          server, which only does so once every joint is within 5 mm).
        - A failure the server explains (an error message) raises; "<joint> blocked at"
          raises JointBlocked.
        - The unpatched MuJoCo sim server reports ABORTED with no message after every
          move (it checks the wheels with a call its stretch_mujoco version does not
          support). With aborted_ok_tol > 0 the move then counts as done if joint_states
          shows every joint within that distance of its target.
        With joint speed limits, gripper joints move in a goal of their own: HelloNode
        gives every joint without a speed 0.0 once one joint in a goal has one."""
        self.check_stop()
        if self.rcfg["switch_modes"]:
            self.set_driver_mode("position")
        limited = self._speed_limited(pose) is not pose
        grip = {j: x for j, x in pose.items() if j in GRIPPER_JOINTS}
        if limited and grip and len(grip) < len(pose):
            self.move({j: x for j, x in pose.items() if j not in GRIPPER_JOINTS}, timeout)
            self.move(grip, timeout)
            return
        goal_pose = self.driver_pose(pose if grip else self._speed_limited(pose),
                                     self.yaw_offset())
        handle = self._send(goal_pose, pose, timeout)
        self._goal = handle
        try:
            result = self.wait_future(handle.get_result_async(), timeout)
            if result is None:
                _cancel(handle)  # timed out: stop the joints instead of leaving them moving
        except BaseException:
            _cancel(handle)
            raise
        finally:
            self._goal = None
        if result is None:
            raise RuntimeError(f"move did not finish in {timeout:.0f} s: {pose}")
        self.check_stop()
        if result.status == GoalStatus.STATUS_SUCCEEDED:
            return
        why = result.result.error_string if result.result is not None else ""
        if why:
            error = JointBlocked if "blocked" in why else RuntimeError
            raise error(f"move failed (status {result.status}): {why}; pose {pose}")
        tol = self.rcfg["aborted_ok_tol"]
        if tol <= 0.0:
            raise RuntimeError(f"move failed (status {result.status}); pose {pose}")
        missed = self._wait_joints_reach(pose, timeout, tol)
        if missed:
            raise RuntimeError(f"move failed (status {result.status}); "
                               f"not at target: {missed}; pose {pose}")
        if not self.warned_abort:
            self.warned_abort = True
            self.get_logger().warn(
                f"the trajectory server reported status {result.status}, but the joints "
                "reached their targets; accepting (unpatched sim driver, warned once; "
                "see sim/patches)")

    def _wait_joints_reach(self, pose, timeout, tol, still_s=1.0, still_m=0.001):
        """The sim's server gives up after 5 s of *wall* time, so a slow sim reports a
        move as done (or aborted) while the joints are still on their way. Keep waiting
        (ROS time) while any joint is still moving; return the joints that stopped short
        of their target ({} if all reached), or those missing at the timeout."""
        t0 = self.now()
        last_move_t = t0
        prev = {j: self.joint_pos(j) for j in pose}
        while True:
            missed = self._joints_missed(pose, tol)
            now = self.now()
            if not missed or now - t0 > timeout or self.clock_stalled():
                return missed
            cur = {j: self.joint_pos(j) for j in pose}
            if any(cur[j] is not None and prev[j] is not None and abs(cur[j] - prev[j]) > still_m
                   for j in missed):
                last_move_t, prev = now, cur
            elif now - last_move_t > still_s:
                return missed  # stopped short
            self._idle(0.05)

    def _joints_missed(self, pose, tol):
        """{joint: (target, actual)} for joints in `pose` not within `tol`."""
        missed = {}
        for joint, target in pose.items():
            if joint in GRIPPER_JOINTS:
                continue
            actual = self.joint_pos(joint)
            if actual is None:
                continue  # not reported in joint_states: cannot check
            if abs(float(target) - actual) > tol:
                missed[joint] = (round(float(target), 3), round(actual, 3))
        return missed

    def _send(self, goal_pose, pose, timeout):
        """Send `goal_pose` (driver angles) without waiting for it to finish; returns the
        accepted goal handle. `pose` is only for the error messages."""
        future = self.move_to_pose(goal_pose, blocking=False)
        if future is None:
            raise RuntimeError(f"invalid move (see the move_to_pose error above): {pose}")
        try:
            handle = self.wait_future(future, timeout)
        except BaseException:
            # stopped before the goal was even accepted: cancel it as soon as it is
            _cancel_when_accepted(future)
            raise
        if handle is None:
            # not answered in time, but it may still be accepted later: don't let it run
            _cancel_when_accepted(future)
            raise RuntimeError(f"move not answered in {timeout:.0f} s: {pose}")
        if not handle.accepted:
            raise RuntimeError(f"move rejected: {pose}")
        return handle

    def joint_pos(self, name):
        """The joint's position from joint_states; the wrist yaw less wrist_yaw_offset."""
        js = self.joint_state
        if name in js.name:
            pos = float(js.position[js.name.index(name)])
            return pos - self.yaw_offset() if name == WRIST_YAW else pos
        return None

    def yaw_offset(self):
        return float(self.rcfg.get("wrist_yaw_offset", 0.0))

    @staticmethod
    def driver_pose(pose, yaw_offset):
        """A pose in true angles -> what to send the driver: the wrist yaw plus
        `yaw_offset` (values may be positions or (position, speed, acceleration))."""
        if not yaw_offset or WRIST_YAW not in pose:
            return pose
        out = dict(pose)
        x = out[WRIST_YAW]
        out[WRIST_YAW] = ((float(x[0]) + yaw_offset,) + tuple(x[1:]) if isinstance(x, tuple)
                          else float(x) + yaw_offset)
        return out

    def joint_effort(self, name):
        """The joint's effort from joint_states, or None if not reported (the sim reports
        none for the gripper: all zeros count as not reported)."""
        js = self.joint_state
        if name in js.name and len(js.effort) == len(js.name):
            e = float(js.effort[js.name.index(name)])
            return e if e != 0.0 else None
        return None

    def close_gripper(self, closed, squeeze, max_effort=0.0, step=0.05, stall_tol=0.01,
                      effort_rise=0.0, baseline_steps=2, min_open=0.0, speed=0.0):
        """Close the gripper until it touches something, then squeeze a little (roadmap 1.7).

        With `speed` > 0 (finger units/s): in one move, watching joint_states as it goes
        (close_gripper_continuous). Otherwise step by step, as follows.
        Closes in `step`s toward `closed` (finger units). Contact is when, after a step:
        - the fingers stopped `stall_tol` short of the command (something stiff), or
        - |effort| passed `max_effort` (> 0), or
        - the effort moved more than `effort_rise` (> 0) away from what it read over the
          first `baseline_steps` steps, while the fingers still closed on air. A single
          Solo cup gives way, so the fingers never stop on it: on the real robot they
          crushed it flat and found "nothing". Only the effort shows the touch.
        Effort only where joint_states reports it (not in the sim). Then holds at the
        contact position minus `squeeze`, so the grip force is set by `squeeze`, not by
        how far `closed` is past the object. A touch with the fingers less than `min_open`
        short of `closed` is the fingertips meeting, not an object: closed on nothing (on
        the real robot their effort rose past effort_rise at -0.099 of -0.100, and the run
        reported a cup it did not hold). Returns (finger position, contact), and
        keeps the free-closing effort in self.grip_effort_base (None if not reported)."""
        if speed > 0.0:
            return self.close_gripper_continuous(closed, squeeze, speed, max_effort,
                                                 effort_rise, min_open)
        joint = "joint_gripper_finger_left"
        pos = self.joint_pos(joint)
        if pos is None:
            raise RuntimeError(f"no {joint} in joint_states")
        log = self.get_logger().info
        cmd, free = pos, []
        self.grip_effort_base = None
        while cmd > closed:
            cmd = max(cmd - step, closed)
            self._move_gripper(joint, cmd)
            pos = self.wait_joint_still(joint) or self.joint_pos(joint)
            effort = self.joint_effort(joint)
            rise = None
            if effort is not None:
                if len(free) < baseline_steps:
                    free.append(effort)
                    self.grip_effort_base = float(np.median(free))
                else:
                    rise = abs(effort - self.grip_effort_base)
            log(f"gripper step: commanded {cmd:+.3f}, at {pos:+.3f}, effort "
                f"{'n/a' if effort is None else f'{effort:+.1f}'}"
                f"{'' if rise is None else f' ({rise:.1f} from the free close)'}")
            touched = (pos - cmd > stall_tol
                       or (max_effort > 0.0 and effort is not None and abs(effort) > max_effort)
                       or (effort_rise > 0.0 and rise is not None and rise > effort_rise))
            if touched and pos - closed < min_open:
                log(f"gripper fingers met at {pos:+.3f} (closed is {closed:+.3f}): nothing "
                    f"between them")
                return pos, False
            if touched:
                hold = max(pos - squeeze, closed)
                self._move_gripper(joint, hold)
                log(f"gripper touched something at {pos:+.3f} (commanded {cmd:+.3f}, effort "
                    f"{'n/a' if effort is None else f'{effort:.1f}'}); holding at {hold:+.3f}")
                return self.wait_joint_still(joint) or self.joint_pos(joint), True
        log(f"gripper closed to {pos:+.3f} without touching anything")
        return pos, False

    def close_gripper_continuous(self, closed, squeeze, speed, max_effort=0.0,
                                 effort_rise=0.0, min_open=0.0):
        """close_gripper in one move: one goal toward `closed` at `speed` finger units/s,
        joint_states checked every 0.02 s by a grip.CloseWatch (the same contact rules
        as the step-by-step close, see grip.py). On contact the goal is cancelled (the
        real driver then holds the gripper where it is) and the gripper holds at the
        contact position minus `squeeze`. The step-by-step close took ~0.75 s per 0.025
        finger units (5-6 s to the cup on the real robot); this ~1.5 s. Returns (finger
        position, contact) and sets self.grip_effort_base, as close_gripper does."""
        joint = "joint_gripper_finger_left"
        start = self.joint_pos(joint)
        if start is None:
            raise RuntimeError(f"no {joint} in joint_states")
        self.grip_effort_base = None
        self.check_stop()
        if self.rcfg["switch_modes"]:
            self.set_driver_mode("position")
        watch = CloseWatch(closed, effort_rise=effort_rise, max_effort=max_effort,
                           min_open=min_open)
        # the driver passes the speed on to the gripper's motor unconverted (motor rad/s)
        v = speed * GRIPPER_MOTOR_RAD_PER_FINGER
        goal = {joint: (float(closed), v, GRIPPER_ACCEL_PER_SPEED * v)}
        timeout = 3.0 + 2.0 * max(start - closed, 0.0) / speed
        t0 = self.now()
        handle = self._send(goal, goal, 10.0)
        self._goal = handle
        result = handle.get_result_async()
        seen, out = None, None
        try:
            while out is None:
                self._idle(0.02)
                js = self.joint_state
                stamp = (js.header.stamp.sec, js.header.stamp.nanosec)
                key = stamp if any(stamp) else self.now()  # no stamp: every poll
                if key != seen:
                    seen = key
                    t = stamp[0] + stamp[1] * 1e-9 if any(stamp) else self.now()
                    out = watch.add(t, self.joint_pos(joint), self.joint_effort(joint))
                if out is None and (result.done() or self.now() - t0 > timeout):
                    why = ("the goal ended" if result.done()
                           else f"not decided in {timeout:.1f} s")
                    out = watch.finish(self.now(), self.joint_pos(joint),
                                       self.joint_effort(joint), why)
            if out["why"] == "reached closed":
                self.wait_future(result, 2.0)  # let it close the last 0.02
            if not result.done():
                _cancel(handle)
                self.wait_future(result, 2.0)
        except BaseException:
            _cancel(handle)
            raise
        finally:
            self._goal = None
        took = self.now() - t0
        self.grip_effort_base = watch.free_effort()
        stopped = self.wait_joint_still(joint) or self.joint_pos(joint)
        # From where the effort first rose, not where the touch was decided: see grip.py
        hold = max(out["touch"] - squeeze, closed) if out["contact"] else None
        if hold is not None:
            self._move_gripper(joint, hold)
            pos = self.wait_joint_still(joint) or self.joint_pos(joint)
        else:
            pos = stopped
        moved = start - out["pos"]
        t_move = out["t"] - watch.samples[0][0] if watch.samples else 0.0

        def fmt(e):
            return "n/a" if e is None else f"{e:+.1f}"
        self.get_logger().info(
            f"gripper close at {speed:.2f}/s: {start:+.3f} -> {out['pos']:+.3f} in "
            f"{took:.2f} s ({moved / t_move if t_move > 0 else 0.0:.2f}/s measured), "
            f"{len(watch.samples)} samples at {watch.rate():.0f}/s, free-close effort "
            f"{fmt(watch.free_effort())}, effort {fmt(out['effort'])} at the stop; "
            f"{'contact' if out['contact'] else 'no contact'}: {out['why']}"
            + (f", the effort rose from {out['touch']:+.3f}" if out["contact"] else "")
            + f"; stopped at {stopped:+.3f} ({out['pos'] - stopped:+.3f} past it)"
            + (f", holding at {hold:+.3f}, now {pos:+.3f}" if hold is not None else ""))
        self.get_logger().info(f"gripper close trace (position/effort): {watch.trace()}")
        return pos, out["contact"]

    def _move_gripper(self, joint, target):
        """Command the gripper. A goal it cannot reach because the fingers stopped on
        something counts as done, which is what close_gripper looks for: the patched sim
        reports "<joint> blocked at"; the real driver gives up after its
        default_goal_timeout_s (10 s) and keeps the gripper pushing toward the target,
        which is what holds a cup."""
        try:
            self.move({joint: target})
        except JointBlocked:
            pass
        except RuntimeError as e:
            if "default_goal_timeout" not in str(e):
                raise

    def wait_joint_still(self, name, still_m=0.001, window_s=0.2, timeout=3.0):
        """Wait until the joint moved less than `still_m` over `window_s` (ROS time);
        returns its position."""
        t0 = self.now()
        history = []
        while self.now() - t0 < timeout and not self.clock_stalled():
            now, pos = self.now(), self.joint_pos(name)
            if pos is None:
                return None
            history.append((now, pos))
            old = [p for t, p in history if now - t >= window_s]
            if old and abs(pos - old[-1]) < still_m:
                return pos
            self._idle(0.05)
        return self.joint_pos(name)

    def move_joint_precise(self, joint, target, limits, tol=0.01, tries=None):
        """Move one joint to within `tol` of `target`.

        The unpatched sim reports success once a joint is within 5 cm, so re-command with
        the remaining error added until it is within `tol` (at most `tries` moves,
        default the joint_tries parameter), then send the true target so it does not
        creep past. If something blocks the joint, stop correcting (commanding past the
        target would only shove what is in the way) and raise JointBlocked. Raises
        RuntimeError if the joint is still off after all tries."""
        tries = int(tries or self.rcfg["joint_tries"])
        cmd = target
        for _ in range(tries):
            blocked = None
            try:
                self.move({joint: float(np.clip(cmd, *limits))})
            except JointBlocked as e:
                blocked = e
            actual = self.wait_joint_still(joint)
            if actual is None:
                self.get_logger().warn(f"no joint state for {joint}; skipping correction")
                return
            err = target - actual
            self.get_logger().info(f"{joint}: target {target:.3f}, actual {actual:.3f} "
                                   f"({err * 100:+.1f} cm)")
            if abs(err) < tol:
                if cmd != target:
                    self.move({joint: target})
                return
            if blocked is not None:
                if cmd != target:
                    try:
                        self.move({joint: target})
                    except JointBlocked:
                        pass  # still blocked; it now pushes only toward the true target
                raise JointBlocked(f"{joint} blocked {err * 100:+.1f} cm short of "
                                   f"{target:.3f} (something is in the way): {blocked}")
            cmd += err
        raise RuntimeError(f"{joint} did not get within {tol * 100:.1f} cm of {target:.3f} "
                           f"in {tries} moves (last {err * 100:+.1f} cm off)")

    # ----------------------------------------------------------------------- TF
    def lookup(self, target, source):
        """(R, t) mapping points in `source` into `target`, or None."""
        if not self.tf2_buffer.can_transform(target, source, Time(),
                                             timeout=Duration(seconds=0.5)):
            self.get_logger().warn(f"TF {source} -> {target} unavailable",
                                   throttle_duration_sec=2.0)
            return None
        # Not hm.get_p1_to_p2_matrix: in our VM its ros2_numpy reads the quaternion as
        # (w, x, y, z) instead of (x, y, z, w), so its rotations are wrong (positions are
        # right). Found 2026-11-22 when every cup measurement failed.
        try:
            tf = self.tf2_buffer.lookup_transform(target, source, Time())
        except Exception as e:  # noqa: BLE001 - tf2 raises several exception types
            self.get_logger().warn(f"TF {source} -> {target}: {e}", throttle_duration_sec=2.0)
            return None
        q, p = tf.transform.rotation, tf.transform.translation
        return quat_to_mat(q.x, q.y, q.z, q.w), np.array([p.x, p.y, p.z])

    def arm_offsets(self, base_frame="base_link", grasp_frame="link_grasp_center"):
        """Grasp point relative to the lift and arm, from TF and joint states:
        h = grasp z - lift, c = -grasp y - extension (the arm reaches along -y),
        x = grasp x, all in base_frame. None if TF or joint states are missing."""
        T = self.lookup(base_frame, grasp_frame)
        lift, ext = self.joint_pos("joint_lift"), self.joint_pos("wrist_extension")
        if T is None or lift is None or ext is None:
            return None
        g = T[1]
        off = self.yaw_offset()
        if off:
            # TF shows the gripper at the yaw reading, wrist_yaw_offset away from where it
            # really is: turn the grasp point back about the wrist yaw axis (the URDF's
            # joint_wrist_yaw turns about its frame's -z)
            W = self.lookup(base_frame, "link_wrist_yaw")
            if W is None:
                return None
            axis = W[0] @ np.array([0.0, 0.0, -1.0])
            g = W[1] + motion.rotate_about(g - W[1], axis, -off)
        return {"h": g[2] - lift, "c": -g[1] - ext, "x": g[0]}

    # --------------------------------------------------------------------- base
    def enter_navigation_mode(self):
        """Navigation mode: the base takes cmd_vel (streamed by us). Every other joint
        still takes move_to_pose goals; with switch_modes, move() switches to position
        mode for them and the next base move switches back (roadmap 1.3b)."""
        self.set_driver_mode("navigation")

    def set_driver_mode(self, mode):
        """'navigation' (we stream cmd_vel), 'position' (arm and head moves), or 'nav2'
        (navigation mode, but we stop streaming so Nav2's cmd_vel is the only one)."""
        if mode == self.driver_mode:
            return
        was_streaming = self.nav_active
        with self._pub_lock:
            self.cmd_v = self.cmd_w = 0.0
            if self.nav_active:
                self._publish_cmd()  # a last zero before we stop streaming
            self.nav_active = False
        if mode == "position":
            if was_streaming:
                self._wait_base_stopped()
            self.switch_to_position_mode()
        else:
            self.switch_to_navigation_mode()
        self.driver_mode = mode
        self.nav_active = mode == "navigation"

    def _wait_base_stopped(self, still_m=0.0005, still_rad=0.001, window_s=0.15, timeout=1.0):
        """Wait until odometry shows the base standing still. The sim driver only applies
        cmd_vel to the wheels in navigation mode (in a 30 Hz loop): switched to position
        mode before it applied our last zero, the wheels kept the last speed, and the base
        drove on through the arm moves that followed (0.15 m to 0.6 m in the sim).
        Plain sleeps, not _idle: this also runs while stopping."""
        t0, history = time.time(), []
        while time.time() - t0 < timeout:
            pose, now = self.odom_pose(), time.time()
            if pose is None:
                return
            history.append((now, pose))
            old = [p for t, p in history if now - t >= window_s]
            if old and np.hypot(pose[0] - old[-1][0], pose[1] - old[-1][1]) < still_m \
                    and abs(np.arctan2(np.sin(pose[2] - old[-1][2]),
                                       np.cos(pose[2] - old[-1][2]))) < still_rad:
                return
            time.sleep(0.02)
        self.get_logger().warn(f"the base was still moving {timeout:.1f} s after stopping it")

    def _base_mode(self):
        """Make sure our base commands reach the driver (navigation mode)."""
        if not self.nav_active:
            if self.rcfg["switch_modes"] or self.driver_mode is None:
                self.set_driver_mode("navigation")
            else:
                raise RuntimeError("base moves need navigation mode")

    def _on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self._odom = (float(p.x), float(p.y), float(yaw))
        self.odom_count += 1

    def odom_pose(self):
        return self._odom

    def _publish_cmd(self):
        msg = Twist()
        msg.linear.x = float(self.cmd_v)
        msg.angular.z = float(self.cmd_w)
        self.cmd_vel_pub.publish(msg)

    def _stream_loop(self):
        """Re-send the current command every 1/CMD_VEL_HZ wall seconds (see CMD_VEL_HZ)."""
        while rclpy.ok():
            if self.nav_active:
                try:
                    with self._pub_lock:  # so a stale speed is never sent after a new one
                        self._publish_cmd()
                except Exception:  # noqa: BLE001 - publisher gone during shutdown
                    return
            time.sleep(1.0 / CMD_VEL_HZ)

    def drive(self, v, w=0.0):
        """Set the base speed (capped at max_base_speed) and turn rate w (rad/s, capped at
        max_turn_rate); the stream thread keeps re-sending them to the driver. drive(0.0)
        (stop) is always allowed; anything else raises StopRequested after a stop."""
        if v != 0.0 or w != 0.0:
            self.check_stop()
            self._base_mode()
        cap = float(self.rcfg["max_base_speed"])
        with self._pub_lock:
            self.cmd_v = float(np.clip(v, -cap, cap))
            wcap = float(self.rcfg["max_turn_rate"])
            self.cmd_w = float(np.clip(w, -wcap, wcap))
            self._publish_cmd()

    def turn_by(self, angle, *, w_max=0.3, w_min=0.08, decel=0.5, tol=0.005,
                stall_s=2.0, timeout_s=30.0):
        """Turn the base in place by `angle` rad (+ = counterclockwise), steered by the
        odometry yaw (roadmap 1.3b). Returns the angle turned; raises on a stall or a
        timeout. The command is always left at 0."""
        self._base_mode()
        start = self.odom_pose()
        if start is None:
            raise RuntimeError(f"no odometry on {self.odom_topic}")
        t0 = stall_t = self.now()
        turned = stall_ref = 0.0
        try:
            while rclpy.ok():
                now = self.now()
                yaw = self.odom_pose()[2]
                turned = float(np.arctan2(np.sin(yaw - start[2]), np.cos(yaw - start[2])))
                w = motion.base_speed(angle - turned, w_max, w_min, decel, tol)
                if w == 0.0:
                    break
                if abs(turned - stall_ref) > 0.002:
                    stall_ref, stall_t = turned, now
                elif now - stall_t > stall_s:
                    raise RuntimeError(f"base stalled turning at {turned:+.3f} of "
                                       f"{angle:+.3f} rad")
                if now - t0 > timeout_s:
                    raise RuntimeError(f"turn_by timed out at {turned:+.3f} of {angle:+.3f} rad")
                self.drive(0.0, w)
                self._idle(1.0 / DRIVE_HZ)
        finally:
            self.drive(0.0)
        return turned

    def drive_by(self, distance, *, v_max, v_min, decel, tol=0.003, stall_s=2.0,
                 timeout_s=None, max_reversals=3):
        """Drive `distance` meters along the current heading, steered by /odom, turning
        back to the starting heading as it goes (HEADING_GAIN).
        Returns the progress reached; raises RuntimeError on a stall or timeout
        (both in ROS time). The default timeout is 30 s plus twice the time the distance
        takes at v_min, so long drives (SEARCH) do not time out at low speeds. The
        command is always left at 0, even on an exception, a stop request or Ctrl+C."""
        self._base_mode()
        start = self.odom_pose()
        if start is None:
            raise RuntimeError(f"no odometry on {self.odom_topic}")
        if timeout_s is None:
            timeout_s = 30.0 + 2.0 * abs(distance) / max(v_min, 0.01)
        t0 = stall_t = self.now()
        progress = stall_ref = 0.0
        last_sign, reversals = 0.0, 0
        try:
            while rclpy.ok():
                now = self.now()
                progress = motion.progress_along(start, self.odom_pose()[:2])
                v = motion.base_speed(distance - progress, v_max, v_min, decel, tol)
                if v == 0.0:
                    break
                sign = float(np.sign(v))
                if last_sign and sign != last_sign:
                    reversals += 1
                    if reversals > max_reversals:
                        self.get_logger().warn(
                            f"drive_by: stopping after {reversals - 1} reversals, "
                            f"{(distance - progress) * 100:+.1f} cm from the target")
                        break
                last_sign = sign
                if abs(progress - stall_ref) > 0.001:
                    stall_ref, stall_t = progress, now
                elif now - stall_t > stall_s:
                    raise RuntimeError(
                        f"base stalled at {progress:+.3f} of {distance:+.3f} m "
                        f"(command {v:+.3f} m/s; try a larger v_min)")
                if now - t0 > timeout_s:
                    raise RuntimeError(
                        f"drive_by timed out at {progress:+.3f} of {distance:+.3f} m")
                if self.clock_stalled():
                    raise RuntimeError(f"the ROS clock stopped for {CLOCK_STALL_S:.0f} s "
                                       f"during drive_by (did the sim freeze?)")
                yaw_err = float(np.arctan2(np.sin(self.odom_pose()[2] - start[2]),
                                           np.cos(self.odom_pose()[2] - start[2])))
                w = float(np.clip(-HEADING_GAIN * yaw_err, -HEADING_MAX_W, HEADING_MAX_W))
                self.drive(v, w)
                self._idle(1.0 / DRIVE_HZ)
        finally:
            self.drive(0.0)
        return progress
