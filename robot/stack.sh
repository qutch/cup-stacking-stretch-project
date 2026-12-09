#!/usr/bin/env bash
# Stack the whole pyramid on the real Stretch with one command and no Enter presses. It
# runs robot/run_stack_loop_robot.sh (the same checks, logs and stopping) with --no-confirm;
# what to choose is how many layers and the wrist yaw offset.
#
#   robot/stack.sh                       # 2 layers: 2 cups on the table, 1 on top (3 cups)
#   robot/stack.sh --layers 3            # 3 layers: 3, then 2, then 1 on top (6 cups)
#   robot/stack.sh --offset 0.9          # wrist_yaw_offset in rad (default 0.873)
#   robot/stack.sh 3 0.9                 # the same as --layers 3 --offset 0.9
#   robot/stack.sh --layers 3 --first-cup 4    # carry on from cup 4 after a failure
#   robot/stack.sh --no-survey           # no memory: find each cup from where the robot is
#   robot/stack.sh --square-every-cup    # find_cup squares up to the table for every cup
#
# For the demo, robot/stack_memory.sh and robot/stack_no_memory.sh run this with the
# memory on and off; they take the same options.
#
# --layers is also the number of cups on the table (--base 2 or 3). By default (robot.yaml)
# the run first looks for every loose cup at once, remembers where each one is and then
# goes straight to each (pyramid_survey, the memory), and find_cup squares up to the table
# edge for the first cup only (pyramid_square_once). --survey turns the memory on whatever
# the parameter file says; --no-survey and --square-every-cup turn those off.
#
# Other options go on to run_stack_loop_robot.sh as they are: --first-cup K, --cups N,
# --windows, --square-tol RAD, --gripper-speed V, --build, --logs DIR, --config FILE (see
# its --help).
#
# Before running: the driver and the head camera running (README: "First runs on the real
# robot"), the robot homed, the runstop released, every cup rim down on the table on the
# arm side and off the tape, and nothing on the tape.
# Stop at any time: Ctrl+C here, the runstop button, or
#   ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty
#
# The layers are place_cup's stack_base_cups: this writes a copy of the parameter file with
# it set (~/stack_cups_logs/stack_loop/robot_<N>layers.yaml) and runs with that copy. The
# output of the last run is also in ~/stack_cups_logs/stack_loop/last_stack_run.txt.

set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WS=${WS:-$(cd "$SCRIPT_DIR/../../.." && pwd)}
export WS

# SURVEY and SQUARE_ONCE: "" keeps what the parameter file says
LAYERS=2 OFFSET=0.873 CFG="" CUPS="" SURVEY="" SQUARE_ONCE="" PASS=() POS=() AGAIN=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --layers|--base) LAYERS=${2:-}; shift ;;
        --offset|--wrist-yaw-offset|--wrist-yaw) OFFSET=${2:-}; shift ;;
        --config) CFG=${2:-}; shift ;;
        --cups) CUPS=${2:-}; shift ;;
        --survey) SURVEY=true; AGAIN+=("$1") ;;
        --no-survey) SURVEY=false; AGAIN+=("$1") ;;
        --square-every-cup) SQUARE_ONCE=false; AGAIN+=("$1") ;;
        --first-cup) PASS+=("$1" "${2:-}"); shift ;;
        --square-tol|--gripper-speed|--logs|--timeout|--step-timeout)
            PASS+=("$1" "${2:-}"); AGAIN+=("$1" "${2:-}"); shift ;;
        --no-confirm) ;;  # always on
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) PASS+=("$1"); AGAIN+=("$1") ;;
        *) POS+=("$1") ;;
    esac
    shift
done
if (( ${#POS[@]} > 2 )); then
    echo "too many arguments: ${POS[*]} (see --help)" >&2
    exit 2
fi
(( ${#POS[@]} >= 1 )) && LAYERS=${POS[0]}
(( ${#POS[@]} >= 2 )) && OFFSET=${POS[1]}

case $LAYERS in
    2|3) ;;
    *) echo "layers $LAYERS: use 2 (2-1, 3 cups) or 3 (3-2-1, 6 cups)" >&2; exit 2 ;;
esac
if ! [[ $OFFSET =~ ^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)$ ]]; then
    echo "offset $OFFSET is not a number of radians (e.g. 0.873)" >&2
    exit 2
fi
ALL=$(( LAYERS * (LAYERS + 1) / 2 ))  # cups in the whole pyramid
CUPS=${CUPS:-$ALL}
if ! [[ $CUPS =~ ^[0-9]+$ ]] || (( CUPS < 1 || CUPS > ALL )); then
    echo "--cups $CUPS: between 1 and $ALL for $LAYERS layers" >&2
    exit 2
fi

# The parameter file with stack_base_cups set to the layers (and the speed-ups off if asked)
SRC=${CFG:-$WS/install/stack_cups/share/stack_cups/config/robot.yaml}
if [[ ! -f $SRC ]]; then
    echo "no parameter file $SRC: build the workspace first (or set WS=... or --config FILE)" >&2
    exit 1
fi
if ! grep -qE '^\s*stack_base_cups:' "$SRC"; then
    echo "$SRC has no stack_base_cups: this version of the code cannot set the layers" >&2
    exit 1
fi
OUT_DIR=$HOME/stack_cups_logs/stack_loop
mkdir -p "$OUT_DIR"
GEN=$OUT_DIR/robot_${LAYERS}layers.yaml
sed -E "s/^(\s*stack_base_cups:).*/\1 $LAYERS   # set by robot\/stack.sh: $LAYERS layers/" \
    "$SRC" > "$GEN"
if ! grep -qE "^\s*stack_base_cups: $LAYERS\b" "$GEN"; then
    echo "could not set stack_base_cups in $GEN" >&2
    exit 1
fi
set_param() {  # set_param <parameter> true|false: in $GEN, if this code has it
    if grep -qE "^\s*$1:" "$GEN"; then
        sed -i -E "s/^(\s*$1:).*/\1 $2   # set by robot\/stack.sh/" "$GEN"
    elif [[ $2 == true ]]; then
        echo "$SRC has no $1: this version of the code cannot turn it on" >&2
        exit 1
    else
        echo "[stack] (this code has no $1: nothing to turn off)"
    fi
}
[[ -n $SURVEY ]] && set_param pyramid_survey "$SURVEY"
[[ -n $SQUARE_ONCE ]] && set_param pyramid_square_once "$SQUARE_ONCE"
state() { grep -E "^\s*$1:" "$GEN" | sed -E 's/^\s*[a-z_]+:\s*([a-z]+).*/\1/'; }
survey=$(state pyramid_survey) square_once=$(state pyramid_square_once)
case $survey in true) memory=on ;; false) memory=off ;; *) memory=n/a ;; esac

echo "[stack] $LAYERS layers ($CUPS of $ALL cups), wrist_yaw_offset $OFFSET rad, no Enter" \
     "presses; memory (survey) $memory, square once ${square_once:-n/a}; parameters $GEN" \
     "(from $SRC)"

# run_stack_loop_robot.sh stops the robot itself on Ctrl+C (its trap); tee -i keeps writing
# while it does. Its own "carry on with" line leaves out the layers and --no-confirm, so the
# line to use is printed below.
LAST=$OUT_DIR/last_stack_run.txt
# A trap, not an ignore: an ignored SIGINT would be ignored in run_stack_loop_robot.sh too,
# and its trap is what stops the robot. This one only lets this script finish its message.
trap ':' INT
"$SCRIPT_DIR/run_stack_loop_robot.sh" --no-confirm --cups "$CUPS" \
    --wrist-yaw-offset "$OFFSET" --config "$GEN" "${PASS[@]}" 2>&1 | tee -i "$LAST"
code=${PIPESTATUS[0]}

echo
if (( code == 0 )); then
    echo "[stack] DONE: $LAYERS layers stacked"
    exit 0
fi
if (( code == 130 )); then
    echo "[stack] stopped (Ctrl+C)"
else
    echo "[stack] FAILED (exit code $code); output in $LAST"
fi
cup=$(grep -oE 'carry on with: .*--first-cup [0-9]+' "$LAST" | grep -oE '[0-9]+$' | tail -1)
if [[ -n $cup ]]; then
    again="--layers $LAYERS --offset $OFFSET --first-cup $cup"
    (( CUPS != ALL )) && again+=" --cups $CUPS"
    (( ${#AGAIN[@]} )) && again+=" ${AGAIN[*]}"
    echo "[stack] to carry on from cup $cup (the cups before it stay on the tape), use this" \
         "rather than the line above:"
    # STACK_CMD: the script that ran this one (stack_memory.sh, stack_no_memory.sh)
    echo "  ${STACK_CMD:-$0} $again"
fi
exit "$code"
