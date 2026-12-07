#!/usr/bin/env bash
# Run the 2-1 pyramid on the real Stretch: find_cup -> carry_to_stack -> place_cup, once
# per cup, in one stack_pyramid process, stopping at the first step that does not end DONE
# (README: "The 2-1 pyramid, cups rim down"). Uses config/robot.yaml. Nothing here starts
# or talks to the sim.
#
# Start the driver and the head camera first (README: "First runs on the real robot"):
#   ros2 launch stretch_core stretch_driver.launch.py mode:=navigation broadcast_odom_tf:=True
#   ros2 launch stretch_core stretch_realsense.launch.py
# Put the cups rim down on the table on the robot's arm side, with the blue tape in view.
#
#   robot/run_stack_loop_robot.sh                  # 3 cups, Enter before every step
#   robot/run_stack_loop_robot.sh --cups 1         # one cup only
#   robot/run_stack_loop_robot.sh --first-cup 2    # carry on from cup 2 after a failure
#   robot/run_stack_loop_robot.sh --windows        # find_cup's camera windows (slow over ssh -X)
#   robot/run_stack_loop_robot.sh --wrist-yaw-offset 0.873   # this robot's wrist yaw fix
#   robot/run_stack_loop_robot.sh --gripper-speed 0           # the old step-by-step close
#
# Options:
#   --cups N          cups to place (default 3)
#   --first-cup K     start at cup K, e.g. after a failed run (default 1); the cups before
#                     it must already be on the tape
#   --config FILE     parameter file (default: stack_cups' installed config/robot.yaml)
#   --wrist-yaw-offset RAD
#                     wrist_yaw_offset for all three steps: how far (rad) the wrist yaw
#                     reading is from where the wrist really is (default: the config's
#                     value; stretch-re2-2204 has needed 0.873 until its wrist is re-homed)
#   --square-tol RAD  find_cup's square_tol: how close to square with the table edge the base
#                     must be before it stops turning (default 0.02, as stack_pyramid.sh
#                     uses; robot.yaml has 0.01)
#   --gripper-speed S
#                     gripper_close_speed (finger units/s): close the gripper in one move
#                     at this speed, stopping at contact; 0 = the old step-by-step close
#                     (default: the config's value, robot.yaml 0.15)
#   --no-confirm      run without stopping before each step (step_confirm:=false); by
#                     default robot.yaml's step_confirm is kept
#   --windows         show find_cup's camera and red-mask windows
#   --build           colcon build --packages-select stack_cups before running
#   --timeout S       seconds before the run is stopped and counted as failed (default
#                     3600; time spent waiting at a [STEP] counts too)
#   --logs DIR        where the log goes (default ~/stack_cups_logs/stack_loop/<time>):
#                     stack_pyramid.log, each line naming its step (stack_pyramid.find_cup)
#
# Before moving anything it checks that the driver and camera are up
# (check_interfaces), the robot is homed and the runstop is released.
#
# With step_confirm, each node waits at "[STEP] next: ..."; press Enter in this terminal to
# go on (the script publishes /stack_cups/continue for you; publishing it from another
# terminal also works). The nodes run in their own process group, so Ctrl+C reaches them
# once, through the trap below, and they stop the robot themselves.
#
# Stopping: Ctrl+C here, `ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty`, or the
# runstop button. The script never starts or stops the driver or the camera.
#
# The workspace is the folder three levels above this script (<ws>/src/<repo>/robot);
# set WS=... to use another. Exit code 0 only if every cup was placed.

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WS=${WS:-$(cd "$SCRIPT_DIR/../../.." && pwd)}

CUPS=3 FIRST_CUP=1 CFG="" YAW_OFFSET="" GRIP_SPEED="" SQUARE_TOL=0.02 CONFIRM=1 WINDOWS=0 BUILD=0 TIMEOUT=3600 LOGS=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --cups) CUPS=$2; shift ;;
        --first-cup) FIRST_CUP=$2; shift ;;
        --config) CFG=$2; shift ;;
        --wrist-yaw-offset|--wrist-yaw) YAW_OFFSET=$2; shift ;;
        --square-tol) SQUARE_TOL=$2; shift ;;
        --gripper-speed) GRIP_SPEED=$2; shift ;;
        --no-confirm) CONFIRM=0 ;;
        --windows) WINDOWS=1 ;;
        --build) BUILD=1 ;;
        --timeout) TIMEOUT=$2; shift ;;
        --logs) LOGS=$2; shift ;;
        -h|--help) sed -n '2,56p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done
if [[ -n $YAW_OFFSET ]] && ! [[ $YAW_OFFSET =~ ^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)$ ]]; then
    echo "--wrist-yaw-offset $YAW_OFFSET is not a number of radians (e.g. 0.873)" >&2
    exit 2
fi
if ! [[ $SQUARE_TOL =~ ^([0-9]+\.?[0-9]*|\.[0-9]+)$ ]]; then
    echo "--square-tol $SQUARE_TOL is not a positive number of radians (e.g. 0.02)" >&2
    exit 2
fi
[[ $SQUARE_TOL == *.* ]] || SQUARE_TOL=$SQUARE_TOL.0  # ROS wants a double
if [[ -n $GRIP_SPEED ]]; then
    if ! [[ $GRIP_SPEED =~ ^([0-9]+\.?[0-9]*|\.[0-9]+)$ ]]; then
        echo "--gripper-speed $GRIP_SPEED is not a speed of 0 or more (e.g. 0.15, or 0)" >&2
        exit 2
    fi
    [[ $GRIP_SPEED == *.* ]] || GRIP_SPEED=$GRIP_SPEED.0
fi
if (( FIRST_CUP < 1 || FIRST_CUP > CUPS )); then
    echo "--first-cup $FIRST_CUP must be between 1 and --cups $CUPS" >&2
    exit 2
fi

# ROS setup scripts read unset variables, so source them without `set -u`.
set +u
source /opt/ros/humble/setup.bash
if [[ $BUILD -eq 1 ]]; then
    (cd "$WS" && colcon build --packages-select stack_cups) || { echo "build failed" >&2; exit 1; }
fi
if [[ ! -f $WS/install/setup.bash ]]; then
    echo "no $WS/install/setup.bash: build the workspace first (or set WS=...)" >&2
    exit 1
fi
source "$WS/install/setup.bash"
set -u

# Use the running driver's ROS network setting: a terminal with ROS_LOCALHOST_ONLY=1
# (~/stack_cups_logs/env.sh) cannot see a driver started without it, and the other way round
# (check_interfaces then fails on every service, action and TF frame)
driver_pid=$(pgrep -f "stretch_core/stretch_driver --ros-args" | head -1)
if [[ -n $driver_pid && -r /proc/$driver_pid/environ ]]; then
    driver_local=$(tr '\0' '\n' < "/proc/$driver_pid/environ" | sed -n 's/^ROS_LOCALHOST_ONLY=//p')
    driver_local=${driver_local:-0}
    if [[ ${ROS_LOCALHOST_ONLY:-0} != "$driver_local" ]]; then
        echo "ROS_LOCALHOST_ONLY=$driver_local, as the running driver uses (this terminal had" \
             "${ROS_LOCALHOST_ONLY:-it unset})"
    fi
    export ROS_LOCALHOST_ONLY=$driver_local
fi

CFG=${CFG:-$(ros2 pkg prefix --share stack_cups)/config/robot.yaml}
if [[ ! -f $CFG ]]; then
    echo "no parameter file $CFG" >&2
    exit 1
fi
LOGS=${LOGS:-$HOME/stack_cups_logs/stack_loop/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$LOGS"

CHILD_PID="" RELAY_PID=""

# Long commands run in the background and are waited for, so Ctrl+C runs the trap at once
# (bash runs a trap only after a foreground command returns).
run_waited() {
    "$@" &
    CHILD_PID=$!
    wait "$CHILD_PID"
    local code=$?
    CHILD_PID=""
    return "$code"
}

exec 3>&1  # the terminal: a trap writes where the interrupted command's output went

stop_relay() {
    [[ -n $RELAY_PID ]] && kill "$RELAY_PID" 2>/dev/null
    RELAY_PID=""
}
trap stop_relay EXIT

on_interrupt() {
    echo >&3
    echo "interrupted: stopping the robot" >&3
    stop_relay
    if [[ -n $CHILD_PID ]]; then
        # timeout passes the INT to the node's process group; the node then stops the robot
        kill -INT "$CHILD_PID" 2>/dev/null
        wait "$CHILD_PID" 2>/dev/null
    fi
    timeout 5 ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty >/dev/null 2>&1
    exit 130
}
trap on_interrupt INT TERM

# The nodes run under `timeout` in their own process group, so they cannot read this
# terminal: each Enter here becomes a /stack_cups/continue for the node waiting at [STEP].
start_relay() {
    [[ -t 0 ]] || return 0
    exec 4<&0  # without job control a background job reads /dev/null unless redirected
    (
        while IFS= read -r _ <&4; do
            timeout 10 ros2 topic pub --once /stack_cups/continue std_msgs/msg/Empty \
                >/dev/null 2>&1 && echo "(continue sent)" >&3
        done
    ) &
    RELAY_PID=$!
}

check_robot() {  # the driver and camera are up, the robot is homed and not runstopped
    if ! run_waited timeout 30 ros2 run stack_cups check_interfaces \
            >"$LOGS/check_interfaces.log" 2>&1; then
        echo "check_interfaces failed: start the driver and the camera (see --help)" >&2
        grep -v '^PASS' "$LOGS/check_interfaces.log" | tail -15 >&2
        return 1
    fi
    local homed
    homed=$(timeout 10 ros2 topic echo --once /is_homed 2>/dev/null)
    if grep -q 'data: false' <<<"$homed"; then
        echo "the robot is not homed: ros2 service call /home_the_robot std_srvs/srv/Trigger" >&2
        return 1
    fi
    if ! grep -q 'data: true' <<<"$homed"; then
        # ros2's CLI daemon keeps the network setting it started with
        echo "could not read /is_homed (if the robot is homed, the ros2 daemon may be on the" \
             "other ROS_LOCALHOST_ONLY setting: ros2 daemon stop, then run this again)" >&2
        return 1
    fi
    if grep -q '/is_runstopped.*True' "$LOGS/check_interfaces.log"; then
        echo "the robot is runstopped: release the runstop button" >&2
        return 1
    fi
}

run_logged() {  # $1: log file, rest: the command. Returns its exit code.
    local log=$1; shift
    # tee -i: Ctrl+C must not end the log while the node is still stopping the robot
    run_waited timeout -s INT -k 15 "$TIMEOUT" "$@" > >(tee -i "$log") 2>&1
    local code=$?
    sleep 0.2  # let tee finish writing
    [[ $code -eq 124 ]] && echo "TIMEOUT after ${TIMEOUT}s" | tee -a "$log"
    return "$code"
}

if ! check_robot; then
    exit 1
fi
echo "robot ready; config $CFG; logs in $LOGS"
echo "find_cup square_tol $SQUARE_TOL rad"

common=(--ros-args --params-file "$CFG")
if [[ -n $YAW_OFFSET ]]; then
    # ROS wants a double: 1 -> 1.0
    [[ $YAW_OFFSET == *.* ]] || YAW_OFFSET=$YAW_OFFSET.0
    common+=(-p wrist_yaw_offset:=$YAW_OFFSET)
    echo "wrist_yaw_offset $YAW_OFFSET rad"
else
    echo "wrist_yaw_offset from $CFG (pass --wrist-yaw-offset to change it)"
fi
if [[ -n $GRIP_SPEED ]]; then
    common+=(-p gripper_close_speed:=$GRIP_SPEED)
    echo "gripper_close_speed $GRIP_SPEED (0 = step by step)"
else
    echo "gripper_close_speed from $CFG (pass --gripper-speed to change it)"
fi
if [[ $CONFIRM -eq 1 ]]; then
    start_relay
    if [[ -n $RELAY_PID ]]; then
        echo "at each [STEP], press Enter here to go on"
    else
        echo "at each [STEP]: ros2 topic pub --once /stack_cups/continue std_msgs/msg/Empty"
    fi
else
    common+=(-p step_confirm:=false)
fi
if [[ $WINDOWS -eq 1 ]]; then
    common+=(-p show_windows:=true)  # stack_pyramid sets hold_windows false: no waiting
else
    common+=(-p show_windows:=false)
fi

# One process for every cup; stack_pyramid sets grasp, carry_steps and place_flip for each
# step itself. square_tol is find_cup's only.
log=$LOGS/stack_pyramid.log
loop_start=$SECONDS
run_logged "$log" ros2 run stack_cups stack_pyramid "${common[@]}" \
    -p pyramid_cups:="$CUPS" -p pyramid_first_cup:="$FIRST_CUP" -p square_tol:=$SQUARE_TOL
code=$?
stop_relay

echo
echo "===== summary ====="
if [[ $code -eq 0 ]]; then
    echo "PASS: cups $FIRST_CUP-$CUPS placed in $((SECONDS - loop_start)) s; log $log"
    exit 0
fi
where=$(grep -o '\[PYRAMID\] [A-Z]* at cup [0-9]* of [0-9]*, [a-z_]*' "$log" | tail -1)
where=${where#\[PYRAMID\] }
echo "FAILED${where:+: $where} (log: $log)"
cup=$(grep -o 'at cup [0-9]*' <<<"$where" | grep -o '[0-9]*$')
if [[ -n $cup ]]; then
    echo "after fixing it, carry on with: $0 --first-cup $cup --cups $CUPS${YAW_OFFSET:+ --wrist-yaw-offset $YAW_OFFSET}${GRIP_SPEED:+ --gripper-speed $GRIP_SPEED}"
fi
exit 1
