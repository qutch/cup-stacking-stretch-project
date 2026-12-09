#!/usr/bin/env bash
# Demo, WITH memory: stack the pyramid on the real Stretch with one command and no Enter
# presses. Before the first cup the robot looks for every loose cup once and remembers
# where each one is, then drives straight to each remembered cup in turn (pyramid_survey).
#
#   robot/stack_memory.sh                 # 2 cups on the table, 1 on top (3 cups), offset 0.873
#   robot/stack_memory.sh 3               # 3 cups on the table, then 2, then 1 (6 cups)
#   robot/stack_memory.sh 2 0.9           # 2 cups on the table, wrist_yaw_offset 0.9 rad
#   robot/stack_memory.sh --layers 3 --offset 0.9   # the same with names
#   robot/stack_memory.sh --first-cup 3   # carry on from cup 3 after a failure
#
# robot/stack_no_memory.sh is the same without the memory. Both run robot/stack.sh, so
# every option of robot/stack.sh --help works here too. Stop at any time with Ctrl+C or
# the runstop button.

case " $* " in
    *" -h "*|*" --help "*) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
export STACK_CMD=$0  # for the "carry on" line stack.sh prints after a failure
# bash, not the file itself: it still runs if a copy lost its executable bit
exec bash "$(dirname "${BASH_SOURCE[0]}")/stack.sh" --survey "$@"
