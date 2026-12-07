#!/usr/bin/env bash
# Run the 2-1 pyramid loop in the sim: find_cup -> carry_to_stack -> place_cup, once per
# cup, stopping at the first step that does not end DONE (README: "The 2-1 pyramid, cups
# rim down").
#
#   sim/run_stack_loop.sh                       # the sim is already up (cups:=stack)
#   sim/run_stack_loop.sh --launch              # start the sim, run the loop, stop the sim
#   sim/run_stack_loop.sh --launch --runs 4     # 4 full loops, a fresh sim for each
#   sim/run_stack_loop.sh --build --launch      # rebuild stack_cups first
#   sim/run_stack_loop.sh --launch --scene far  # two of the cups at the table's far end
#
# Options:
#   --launch         start `sim.launch.py cups:=stack` (no window) and stop it afterwards
#   --scene NAME     with --launch: the cups:= scene (default stack; far: two cups at the
#                    table's far end from the tape)
#   --viewer         with --launch: show the MuJoCo window (the sim then runs at ~0.8x)
#   --runs N         full loops to run (needs --launch: each starts from a fresh scene)
#   --cups N         cups per loop (default 3)
#   --build          colcon build --packages-select stack_cups before running
#   --step-timeout S seconds before a step is stopped and counted as failed (default 600)
#   --logs DIR       where the logs go (default <workspace>/log/stack_loop/<time>)
#
# The workspace is the folder three levels above this script (<ws>/src/<repo>/sim);
# set WS=... to use another. In a VM, `export MUJOCO_GL=osmesa` first (broken depth
# otherwise). Exit code 0 only if every loop placed every cup.

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WS=${WS:-$(cd "$SCRIPT_DIR/../../.." && pwd)}

LAUNCH=0 VIEWER=0 SCENE=stack RUNS=1 CUPS=3 BUILD=0 STEP_TIMEOUT=600 LOGS=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --launch) LAUNCH=1 ;;
        --viewer) VIEWER=1 ;;
        --scene) SCENE=$2; shift ;;
        --runs) RUNS=$2; shift ;;
        --cups) CUPS=$2; shift ;;
        --build) BUILD=1 ;;
        --step-timeout) STEP_TIMEOUT=$2; shift ;;
        --logs) LOGS=$2; shift ;;
        -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done
if [[ $RUNS -gt 1 && $LAUNCH -eq 0 ]]; then
    echo "--runs $RUNS needs --launch: after one loop the cups are already stacked" >&2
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

CFG=$(ros2 pkg prefix --share stack_cups)/config/sim.yaml
LOGS=${LOGS:-$WS/log/stack_loop/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$LOGS"

SIM_PID="" CHILD_PID=""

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

stop_sim() {
    [[ -z $SIM_PID ]] && return
    # setsid made the launch the leader of its own process group: stop the whole group.
    kill -INT -- "-$SIM_PID" 2>/dev/null
    for _ in $(seq 30); do
        kill -0 -- "-$SIM_PID" 2>/dev/null || break
        sleep 0.5
    done
    kill -KILL -- "-$SIM_PID" 2>/dev/null
    wait "$SIM_PID" 2>/dev/null
    SIM_PID=""
}

exec 3>&1  # the terminal: a trap writes where the interrupted command's output went

on_interrupt() {
    echo >&3
    echo "interrupted: stopping the robot" >&3
    [[ -n $CHILD_PID ]] && kill -INT "$CHILD_PID" 2>/dev/null
    timeout 5 ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty >/dev/null 2>&1
    stop_sim
    exit 130
}
trap on_interrupt INT TERM

start_sim() {  # $1: log file
    if timeout 10 ros2 topic list 2>/dev/null | grep -qx /stretch/joint_states; then
        echo "a robot or sim is already running (/stretch/joint_states exists): stop it, or drop --launch" >&2
        return 1
    fi
    local viewer=false
    [[ $VIEWER -eq 1 ]] && viewer=true
    setsid ros2 launch stack_cups sim.launch.py cups:="$SCENE" use_mujoco_viewer:=$viewer \
        >"$1" 2>&1 &
    SIM_PID=$!
    echo "sim starting (pid $SIM_PID, log $1)"
}

wait_ready() {  # every interface find_cup needs is up, within 180 s
    local start=$SECONDS
    while (( SECONDS - start < 180 )); do
        if [[ -n $SIM_PID ]] && ! kill -0 "$SIM_PID" 2>/dev/null; then
            echo "the sim exited while starting" >&2
            return 1
        fi
        if run_waited timeout 30 ros2 run stack_cups check_interfaces >"$LOGS/check_interfaces.log" 2>&1; then
            sleep 3  # let the cups settle on the table
            return 0
        fi
        run_waited sleep 2
    done
    echo "the sim's interfaces were not all up after 180 s (see $LOGS/check_interfaces.log)" >&2
    return 1
}

run_step() {  # $1: log file, rest: the command. Returns its exit code.
    local log=$1; shift
    run_waited timeout -s INT -k 15 "$STEP_TIMEOUT" "$@" > >(tee "$log") 2>&1
    local code=$?
    sleep 0.2  # let tee finish writing
    [[ $code -eq 124 ]] && echo "TIMEOUT after ${STEP_TIMEOUT}s" | tee -a "$log"
    return "$code"
}

declare -a SUMMARY
PASSED=0
for run in $(seq "$RUNS"); do
    dir=$LOGS/run$run
    mkdir -p "$dir"
    echo "===== run $run of $RUNS ====="
    if [[ $LAUNCH -eq 1 ]]; then
        if ! start_sim "$dir/sim.log"; then exit 1; fi
    fi
    if ! wait_ready; then
        stop_sim
        SUMMARY+=("run $run: FAILED, the sim did not come up")
        continue
    fi

    failed=""
    run_start=$SECONDS
    for cup in $(seq "$CUPS"); do
        for step in find_cup carry_to_stack place_cup; do
            echo "----- run $run, cup $cup of $CUPS: $step -----"
            case $step in
                find_cup) args=(-p show_windows:=false -p grasp:=true) ;;
                carry_to_stack) args=(-p carry_steps:=find_tape,square,align) ;;
                place_cup) args=(-p place_flip:=false) ;;
            esac
            t0=$SECONDS
            if ! run_step "$dir/cup${cup}_$step.log" \
                    ros2 run stack_cups "$step" --ros-args --params-file "$CFG" "${args[@]}"; then
                failed="cup $cup, $step (log: $dir/cup${cup}_$step.log)"
                break 2
            fi
            echo "----- $step done in $((SECONDS - t0)) s -----"
        done
    done

    stop_sim
    if [[ -z $failed ]]; then
        PASSED=$((PASSED + 1))
        SUMMARY+=("run $run: PASS, $CUPS cups placed in $((SECONDS - run_start)) s")
    else
        SUMMARY+=("run $run: FAILED at $failed")
    fi
done

echo
echo "===== summary ====="
printf '%s\n' "${SUMMARY[@]}"
echo "$PASSED of $RUNS loops passed; logs in $LOGS"
[[ $PASSED -eq $RUNS ]]
