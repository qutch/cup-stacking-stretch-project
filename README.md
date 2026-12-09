# Cup stacking with Stretch

ROS 2 Humble code for Hello Robot's Stretch, run in the Stretch MuJoCo simulator and on the
real robot. The `stack_cups` package finds a red cup with the head camera, lines the robot
up with it, and reaches the gripper to it, using depth to avoid hitting the table. With a
cup in the gripper, `carry_to_stack` drives it to the stacking area with Nav2 and parks
lined up with the blue-taped area. It also has the sim scene for the full task (a table with
6 cups and a taped stacking area), per-platform parameter files, and real-robot safety (stop
at any time, slow speeds, one step at a time).

See the [Roadmap](#roadmap) for what is done and what is left.

## Workspace layout

Clone this repo next to Hello Robot's `stretch_ros2` and the course starter package
`parcs_stretch_nav2_WVH` (Nav2 setup and maps) in the same `src/` folder:

```
workspace/
    - src/
        - stretch_ros2/
        - parcs_stretch_nav2_WVH/
        - cup-stacking-stretch-project/
    - build/  install/  log/      (created by colcon)
```

```bash
mkdir -p ~/ws/src && cd ~/ws/src        # any workspace folder name works
git clone https://github.com/hello-robot/stretch_ros2.git -b humble
git clone https://github.com/NU-PARCS/parcs_stretch_nav2_WVH.git
git clone https://github.com/qutch/cup-stacking-stretch-project.git
```

## One-time setup

Needs Ubuntu 22.04 with ROS 2 Humble (on a Mac, an Ubuntu VM in UTM works; on Windows,
WSL 2 with Ubuntu 22.04 works). Follow the team's ROS2 setup guide (PDF), steps 8-10. The
parts that are easy to get wrong:

1. **OpenCV on ARM (Apple Silicon VMs):** pip's `opencv-python` crashes with
   `Illegal instruction`. Use Ubuntu's build:
   `sudo pip3 uninstall -y opencv-python && sudo apt install -y python3-opencv`.
   Re-check after installing `stretch_mujoco`, which pulls pip's version back in:
   `python3 -c "import cv2; print(cv2.__file__)"` must print a `/usr/lib/python3/...` path.
2. **stretch_mujoco is not on PyPI.** Install it from source with submodules:
   ```bash
   mkdir -p ~/repos && cd ~/repos
   git clone https://github.com/hello-robot/stretch_mujoco --recurse-submodules
   cd stretch_mujoco
   sudo $(which uv) pip install --system -e .
   sudo pip3 install -e third_party/robosuite -e third_party/robocasa
   ```
3. **Robot model:** `stretch_urdf_ros_update.py` finds `stretch_description` through the
   *built* workspace, so build that package once first:
   ```bash
   cd ~/ws && source /opt/ros/humble/setup.bash
   colcon build --packages-select stretch_description && source install/setup.bash
   sudo pip3 install hello-robot-stretch-urdf
   stretch_urdf_ros_update.py --model SE3 --tool eoa_wrist_dw3_tool_sg3   # answer y
   ```
4. **ROS dependencies,** including two the sim launch file uses but does not declare. This
   also installs Nav2 and slam_toolbox for `parcs_stretch_nav2`:
   ```bash
   cd ~/ws
   rosdep install --from-paths src --ignore-src -y -r --skip-keys stretch_body
   sudo apt install -y ros-humble-joint-state-publisher ros-humble-control-msgs
   sudo pip3 install ros2_numpy pyquaternion
   sudo pip3 install --force-reinstall --no-cache-dir \
       "numpy==1.23.3" "numba==0.56.4" "llvmlite==0.39.1"     # always last
   ```
5. **Simulator patches:** fixes to `stretch_mujoco`, `stretch_ros2` and
   `parcs_stretch_nav2_WVH` that make the sim run in real time, make arm moves accurate, and
   let Nav2 and SLAM run on the sim (see [Simulator patches](#simulator-patches)):
   ```bash
   ~/ws/src/cup-stacking-stretch-project/sim/patches/apply_patches.sh
   ```
6. **Build:**
   ```bash
   cd ~/ws && source /opt/ros/humble/setup.bash
   colcon build --packages-up-to stretch_simulation stack_cups parcs_stretch_nav2
   colcon build --packages-select stretch_description
   ```
   Do not run a plain `colcon build`; `stretch_deep_perception` fails to build and is not
   needed. After changing anything in `stack_cups`, rebuild it
   (`colcon build --packages-select stack_cups`): `ros2 run` and `ros2 launch` use the
   installed copy.

## Running in the sim

**Terminal 1: simulator with the task scene**

```bash
cd ~/ws && source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch stack_cups sim.launch.py                            # MuJoCo window on
ros2 launch stack_cups sim.launch.py use_mujoco_viewer:=false   # no window
```

The [task scene](#the-task-scene): a room with a table on the robot's arm side, 6 red cups
standing on it, and blue tape marking the stacking area. Options: `cups:=pyramid` (a
finished pyramid on the tape), `seed:=4` (random loose-cup layout), `scene:=default`
(`stretch_mujoco`'s own scene: one red cylinder on a table), `config:=robot` (cup sizes
from `robot.yaml`). The head camera's color and depth are on, the robot starts in
navigation mode, and `odom` → `base_link` is published. With the MuJoCo window on, the sim
ran at about 0.8× real time in our tests; without it, at real time.

The plain simulator launch still works (default scene):

```bash
ros2 launch stretch_simulation stretch_mujoco_driver.launch.py \
    mode:=navigation use_rviz:=false use_robocasa:=false use_cameras:=true \
    cameras:=cam_d435i_rgb,cam_d435i_depth use_mujoco_viewer:=false
```

`use_cameras:=true` is required there; cameras are off by default. `cameras:=` (added by
the patches) renders only the head camera's color and depth, which is all `find_cup` uses.
Each extra camera costs render time. In a VM where depth comes out broken,
`export MUJOCO_GL=osmesa` before launching (see Troubleshooting).

**Terminal 2: find_cup**

```bash
cd ~/ws && source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch stack_cups find_cup.launch.py config:=sim                  # reach to the cup
ros2 launch stack_cups find_cup.launch.py config:=sim grasp:=true      # also close the gripper
ros2 launch stack_cups find_cup.launch.py config:=sim steps:=aim_head,ready   # only these steps
ros2 launch stack_cups find_cup.launch.py config:=sim step_confirm:=true      # confirm each step
```

`config:=` is `sim`, `robot`, or the path of a parameter file. `ros2 run stack_cups find_cup`
also works and uses the sim values. It exits when it is done: exit code 0 after `[DONE]`,
1 after `[FAILED]` or `[STOPPED]` (with `show_windows:=true` it waits for Ctrl+C first).
With `grasp:=true` it ends `[DONE] carrying the cup` in the task scene. It picks the
closest loose cup, skips red cups inside the tape, splits cups that touch, and then keeps
to the same cup (roadmap 1.1). Test scenes: `sim.launch.py cups:=single` (one cup),
`cups:=touching` (two cups rim to rim), `cups:=mixed` (three loose, three placed in the
tape), `cups:=pyramid` (all placed: find_cup fails with "all ... inside the tape"),
`cups:=far` (3 cups rim down, two at the table's far end: from the tape after a placement,
find_cup has to search 1.2-1.5 m along the table; `sim/run_stack_loop.sh --scene far`).

Main parameters. `grasp`, `steps`, `step_confirm` and `show_windows` can be given to
`find_cup.launch.py` as `name:=value`; `ros2 run stack_cups find_cup --ros-args -p name:=value`
sets any parameter.

| Parameter | Sim | Robot | Meaning |
|---|---|---|---|
| `steps` | `all` | `all` | Run only these steps: any of `aim_head,ready,align,reach,carry` (`carry` needs `grasp`) |
| `grasp` | `false` | `false` | Close the gripper at the end |
| `gripper_close_speed` | `0.0` | `0.0` (try `0.1`) | Close the gripper in one move at this speed (finger units/s), watching for contact as it goes; `0.0`: in `gripper_step`s |
| `step_confirm` | `false` | `true` | Before each step, wait for Enter or `/stack_cups/continue` |
| `show_windows` | `true` | `true` | Show the camera and red-mask debug windows |
| `max_base_speed` | `0.3` | `0.1` | Base speed cap, m/s |
| `max_joint_speed_m`, `max_joint_speed_rad` | off | `0.05`, `0.3` | Lift/arm (m/s) and head/wrist (rad/s) speed caps |
| `max_head_speed_rad`, `max_arm_speed_m` | off | `1.0`, `0.14` | Faster caps for the head camera and the arm (0 = use the two above) |
| `cup_height`, `cup_rim_diameter`, ... | 16 oz cup | 16 oz cup | Cup size (placeholder until the real cups are measured) |

Every parameter, with comments, is in `stack_cups/config/sim.yaml` and `robot.yaml`; the
defaults (the sim values) are in `stack_cups/stack_cups/params.py`.

The node logs each phase: `[START]` → `[AIM_HEAD]` → `[READY]` → `[ALIGN]` → `[REACH]` →
`[DONE]`. On any problem it stops the robot and logs `[FAILED] <reason>`; when asked to
stop it logs `[STOPPED] <why>`.

## Placing one cup

The first placement controller assumes the robot is already beside and aligned with the
taped stacking area, holding one upright cup. It does not pick up a cup, navigate to the
area, or loop through all six placements. It detects the tape and cups already inside it,
chooses the first unoccupied position in the flipped 3-2-1 layout, flips the held cup with
the wrist roll, lowers and releases it, then checks the camera for the placed cup.

With the sim and workspace sourced:

```bash
ros2 launch stack_cups place_cup.launch.py config:=sim
```

For a real robot use `config:=robot`; `step_confirm` is enabled there. Before trying the
flip with a cup, run `python3 sim/check_robot_layer.py` and confirm `RESULT PASS wrist roll
flip`. The sim/real wrist limits and cup retention during a flip still need hands-on
verification. Each invocation places at most one cup.

### The 2-1 pyramid, cups rim down (the demo)

Cups start rim down, so `place_flip:=false` skips the flip. Per cup: `find_cup` picks up
the closest loose cup, `carry_to_stack` parks at the tape, `place_cup` puts it in the next
position. In the sim, `cups:=stack` has the demo's 3 cups rim down on the near side of the
table (`face_down:=true` stands the loose cups of the other scenes rim down too).

`stack_pyramid` runs all three steps for every cup in one process, on one node. Run as
separate processes, each step spent 14-20 s in the sim starting Python, importing OpenCV
and ROS, connecting to the driver and waiting for the camera, TF and odometry: about 45 s
of every cup. It sets `grasp:=true`, `hold_windows:=false`,
`carry_steps:=find_tape,square,align` and `place_flip:=false` for the steps itself, and
stops at the first step that does not end DONE, with the cup to carry on from
(`pyramid_first_cup`). Each log line names its step (`[stack_pyramid.find_cup]`), and
`[PYRAMID]` lines give each step's and each cup's time. The carry's last look at the tape
is kept (in odom) for the next cup: `find_cup` counts the cups inside it as placed even
with the tape out of view, and `carry_to_stack` drives toward it and looks there first,
ignoring blue more than 0.3 m from it. `sim/run_stack_loop.sh` and
`robot/run_stack_loop_robot.sh` run it with their checks and a log per run.

Two settings make the run faster:
- **`pyramid_survey`** (on): before the first cup, SURVEY looks for every loose cup at once
  from where the robot starts. It uses the default head pose, then SEARCH's poses until
  it has seen enough cups for the run, and remembers each cup's spot in odom
  (`stack_cups/survey.py`). Each `find_cup` then GOTO drives straight to the remembered cup
  nearest the robot and locks onto the loose cup within `cup_hint_radius` of that spot. It
  no longer looks and searches again from the tape. A spot with no cup there falls back to
  the usual look and SEARCH.
- **`pyramid_square_once`** (on): `find_cup`'s SQUARE runs for the run's first cup only.
  After that the base is already square to the tape's edge from `carry_to_stack`. At the
  tape, where the table ends, the edge fit swung between -5.6 and +6.8 deg, and SQUARE
  failed cup 2 in every run of the sim's far scene.

In the sim's stack scene, finding the three cups took 146 s with both settings off, 126 s
with `pyramid_square_once` alone, and 111 s with both, including a 9 s survey.

```bash
export MUJOCO_GL=osmesa      # in a VM: without it the sim's depth is broken
ros2 launch stack_cups sim.launch.py cups:=stack use_mujoco_viewer:=false
CFG=$(ros2 pkg prefix --share stack_cups)/config/sim.yaml
ros2 run stack_cups stack_pyramid --ros-args --params-file $CFG -p show_windows:=false
ros2 run stack_cups stack_pyramid --ros-args --params-file $CFG -p pyramid_first_cup:=2  # carry on
```

The steps also still run on their own, one step at a time:

```bash
ros2 run stack_cups find_cup --ros-args --params-file $CFG -p show_windows:=false -p grasp:=true
ros2 run stack_cups carry_to_stack --ros-args --params-file $CFG -p carry_steps:=find_tape,square,align
ros2 run stack_cups place_cup --ros-args --params-file $CFG -p place_flip:=false
```

After letting go, `place_cup` raises the open fingers above the cup's top before pulling the
arm in: with the wrist turned to reach a base position, a fingertip caught the cup and
dragged it off the table. It lets go `stack_release_drop` above contact (1.5 cm in
`sim.yaml`, 0.25 cm in `robot.yaml`): the cup
slips down in the gently closed fingers, and lowering it all the way pushed its rim into the
table and tipped it over. The top cup is checked in depth as well as by its red: the red
detection sees it and the two cups under it as one blob.

### The demo on the real robot

Two scripts stack the whole pyramid on the robot with one command and no Enter presses,
with and without the memory (`pyramid_survey`, above):

```bash
robot/stack_memory.sh              # finds every cup once, then goes straight to each
robot/stack_no_memory.sh           # looks for the closest cup again for every cup
robot/stack_memory.sh 3 0.9        # 3 cups on the table (3-2-1, 6 cups), wrist_yaw_offset 0.9
robot/stack_no_memory.sh --layers 3 --offset 0.9   # the same with names
```

The first number is the cups on the table: 2 (the 2-1 pyramid, 3 cups, the default) or 3
(3-2-1, 6 cups). The second is `wrist_yaw_offset` in rad (default 0.873, for
stretch-re2-2204). Both run `robot/stack.sh`, which runs `robot/run_stack_loop_robot.sh`
with its checks (driver, homed, runstop) and logs, so all of `robot/stack.sh --help`
works with either. After a failure they print the line to carry on from the failed cup
(`--first-cup K`). Before running: the driver and the head camera running (step 1 of
[First runs on the real robot](#first-runs-on-the-real-robot)),
the robot homed, the runstop released, every cup rim down on the table on the arm side and
off the tape, and nothing on the tape. Stop at any time with Ctrl+C or the runstop button.

## Stopping and running step by step

Any of these stops the robot at once (roadmap 0.6):

- **Ctrl+C** in the node's terminal,
- `ros2 topic pub --once /stack_cups/stop std_msgs/msg/Empty` from any terminal,
- the robot's **runstop** button (`/is_runstopped`).

A stop sets the base speed to 0, cancels the arm move in progress, calls the driver's
`/stop_the_robot`, and ends the run with `[STOPPED]`. In the sim, each of them (the topic
and Ctrl+C during ALIGN's drive, the runstop during READY) left the base still within
0.6 s, and the node exited cleanly.

To go one step at a time, use `step_confirm:=true` (the default with `config:=robot`): before
each step the node logs `[STEP] next: <step>` and waits for
`ros2 topic pub --once /stack_cups/continue std_msgs/msg/Empty`, or for Enter when it was
started with `ros2 run` (`ros2 launch` gives the node no keyboard). `steps:=` runs only some
steps (for example `steps:=aim_head,ready` to stop with the arm raised above the cup).

## First runs on the real robot

Task 1 has run on a Stretch 3 (stretch-se3-3134); the grasp settings in `robot.yaml`
come from those runs (see the table below). `config:=robot` is slow and step-by-step on
purpose.

On a robot account that has not run ROS 2 code before, the workspace may be only partly
built, and the robot's head calibration may not be installed. Without it the driver logs
`Calibrated backlash params not available`, and the head camera's pan was 3.9° off, so
ALIGN missed the cup by about 4 cm. Once per account:

```bash
cd ~/ament_ws && colcon build --packages-up-to stretch_core stretch_description ros2_numpy stack_cups
pip3 install --user pyquaternion           # hello_helpers needs it
F=$HELLO_FLEET_PATH/$HELLO_FLEET_ID/exported_urdf
cp $F/controller_calibration_head.yaml ~/ament_ws/src/stretch_ros2/stretch_core/config/
sed 's#"\./meshes/#"package://stretch_description/meshes/#g' $F/stretch.urdf \
    > ~/ament_ws/src/stretch_ros2/stretch_description/urdf/stretch.urdf
colcon build --packages-select stretch_core stretch_description
```

Suggested order:

1. Start the driver with odometry TF, the head camera, and (for Nav2) the lidar:
   ```bash
   ros2 launch stretch_core stretch_driver.launch.py mode:=navigation broadcast_odom_tf:=True
   ros2 launch stretch_core stretch_realsense.launch.py
   ros2 launch stretch_core rplidar.launch.py
   ```
2. Check every topic, service, action, joint and TF frame the code uses is there (it only
   listens, nothing moves). Every line should say `PASS`:
   ```bash
   ros2 run stack_cups check_interfaces --nav
   ```
3. Run `find_cup` a step at a time, with the runstop button in reach. Each step waits for
   `ros2 topic pub --once /stack_cups/continue std_msgs/msg/Empty` from a second terminal:
   ```bash
   ros2 launch stack_cups find_cup.launch.py config:=robot steps:=aim_head
   ros2 launch stack_cups find_cup.launch.py config:=robot steps:=aim_head,ready
   ros2 launch stack_cups find_cup.launch.py config:=robot      # all steps, grasp off
   ros2 launch stack_cups find_cup.launch.py config:=robot grasp:=true   # grasp, lift, carry
   ```
   After `[DONE] carrying the cup` the gripper keeps holding the cup while the driver runs.
4. Check the values marked "verify on the robot" in `config/robot.yaml` (gripper
   positions, slowest base speed, `arm_len`, `yaw_sign`; `sim/check_robot_layer.py`
   measures the last two, and it drives the base) and update the file.
5. For Nav2 (`carry_to_stack`, `find_cup`'s navigate step), with the driver and lidar from
   step 1 running:
   ```bash
   ros2 launch stack_cups robot_nav.launch.py use_rviz:=true    # the starter's WVH map
   ```
   It runs the starter's Nav2 bringup with Nav2's `/cmd_vel` sent to the driver's
   `/stretch/cmd_vel` (the starter's `navigation.launch.py` has that remap commented out,
   so Nav2 never moves the base), on wall time, and slower than the starter allows (0.15
   m/s, 0.5 rad/s) while carrying a cup. Give AMCL the robot's pose once in RViz
   (2D Pose Estimate). Uses the starter's `nav2_params.yaml` (lidar only, as tested in the
   sim); `params_file:=.../nav2_voxel_params.yaml` adds the WVH keepout zones (needs the
   spatio-temporal voxel layer plugin; its `robot_radius` is 0.27 m, so set ours to match).
   In the sim, `carry_to_stack` with this file instead of `sim_nav.launch.py` parked the cup
   0.3 cm from the line.

Differences between the real robot and the sim (roadmap 0.3, from the two drivers' code;
`check_interfaces` passes on the sim):

| | Real robot | Sim | How the code handles it |
|---|---|---|---|
| Depth image | `16UC1`, millimeters | `32FC1`, meters | `perception.depth_in_meters` |
| Color image | `rgb8` | `bgr8` | converted to BGR when received |
| `odom` → `base_link` TF | only with `broadcast_odom_tf:=True` | on in `sim.launch.py` | launch argument (step 1) |
| `map` → `odom` TF | from AMCL or SLAM | fixed by the sim driver unless `broadcast_map_tf:=False` | `sim.launch.py` turns it off (patch) |
| Lidar | `/scan` and `/scan_filtered` | `/scan_filtered`; `/scan` added by the patch | patch |
| Gripper position | finger angle (rad): about 0 with the fingertips touching, 0.5 the end stop | the sim's own scale | `gripper_open` 0.45 in `robot.yaml` (about 15 cm apart) |
| Closing on a cup | a goal the fingers cannot reach (stopped on the cup) aborts after `default_goal_timeout_s` (10 s); the gripper keeps pushing | succeeds once the fingers stop (patch) | counts as contact (`CupRobot._move_gripper`) |
| Gripper effort | reported (a 4-cup stack stalled the fingers at -54.8) | not reported | a single Solo cup gives way, so the fingers never stop on it: contact is an effort rise of `gripper_effort_rise` over the free close |
| Head camera pose | needs the robot's head calibration (see above) | exact | |
| `/stop_the_robot` | does not cancel a running arm move | | a stop cancels the move itself |
| Clock | wall time | sim time (`/clock`) | the node switches to sim time when `/clock` exists |

## How it works

| File (`stack_cups/stack_cups/`) | What it is |
|---|---|
| `cup_finder_controller.py` | The `find_cup` step: the phases below |
| `carry_to_stack.py` | The `carry_to_stack` step (task 2): see [Carrying a cup to the stacking area](#carrying-a-cup-to-the-stacking-area) |
| `place_cup_controller.py` | The `place_cup` step (task 4) |
| `stack_pyramid.py` | The `stack_pyramid` node: the three steps for every cup, in one process (see [The 2-1 pyramid](#the-2-1-pyramid-cups-rim-down-the-demo)) |
| `task.py` | `Task`: a step that runs on a shared `CupRobot` node. A process can make only one `HelloNode`, so the steps are not nodes themselves; a step reads what it does not have (`self.move`, `self.now`, ...) from the robot. Each step's `main()` makes a robot for it when run on its own |
| `nav.py` | `Nav2`: AMCL's initial pose, Nav2 goals and Nav2's robot outline, from any `CupRobot` node |
| `tape.py`, `carry.py` | Task 2's math, with no ROS: the taped area from color + depth; map poses, the carry outline, the grip check |
| `robot.py` | `CupRobot`: the starter code's `HelloNode` plus checked joint moves, base moves steered by odometry, and the stop handling above |
| `head_camera.py` | `HeadCamera`: the head camera's frames, and fresh measurements (only while stopped, median of several frames) |
| `align.py` | `align_arm`: line the arm up with a target by driving the base, then finish with the wrist yaw |
| `perception.py`, `motion.py` | The math, with no ROS (easy to test): red mask, depth to 3D, cup, table top and table edge, reach planning |
| `params.py` | Every parameter and its default; `config/*.yaml` set them per platform |
| `sim_scene.py` | The task scene for the MuJoCo sim |
| `check_interfaces.py` | The interface check for the real robot or the sim |

Phases of `find_cup` (the whole run stays in navigation mode: the base takes `cmd_vel` and
the other joints take `move_to_pose` goals):

1. **START:** wait for camera images, depth, camera info, TF and `/odom`.
2. **AIM_HEAD:** point the head camera at the table on the robot's arm side.
3. **READY:** measure the cup, raise the lift above it, straighten the wrist, open the
   gripper, and read the grasp point's offsets from TF.
4. **ALIGN:** locate the cup in 3D from depth (depth points are projected into the color
   image and only those on red pixels are kept), measuring only while stopped, then drive
   the measured offset by odometry; repeat at most `max_drives` times. With
   `use_wrist_yaw`, drive only until the wrist yaw can cover the rest, then turn the wrist
   and check from TF that the grasp point is lined up with the cup.
5. **REACH:** from depth, measure the table top and the table edge. Refuse to move if the
   gripper would be lowered into the table, onto it while retracted, or the cup is out of
   reach. Otherwise lower to cup height and extend. With the patched sim, each move lands
   within 5 mm; if the server reports a joint as blocked (the gripper against the cup), the
   node does not push past the target.

In MuJoCo tests the cup is located within about 1 cm and the table within about 1 cm, and
ALIGN lines the arm up with the cup within about 1 cm. With `grasp:=true` the gripper
closes until the fingers stop on the cup and squeezes `gripper_squeeze` past that
(roadmap 1.7). It closes in `gripper_step`s, or with `gripper_close_speed` > 0 (off on the
robot until it passes a run; try 0.1) in one move while `grip.CloseWatch` checks every
joint_states sample for the same contacts: the effort pressing `gripper_effort_rise` more
than on air, a stall, or the fingertips meeting; then it cancels the move and holds
`gripper_squeeze` past where it decided, but never more open than where the fingers
stopped (opening them off the cup dropped it). The robot reports the effort only ~5 times
a second, so at 0.1/s a touch shows up to ~0.02 late: the step close is the default.
That takes about 1.5 s instead of 5-10 s. Each close logs one `gripper close at` line
(where it stopped, why, and how far past the touch); `-p gripper_close_speed:=0.0` (in the
robot loop script: `--gripper-speed 0`) goes back to the steps; then the lift rises `grasp_check_lift` (8 cm) and the run fails unless the
fingers stay where they were (roadmap 1.8). A 20 g task-scene cup was lifted and carried
(it moved 28 cm with the arm when it retracted). A reach that is blocked short of the cup
is a failure, not `[DONE]`.

Two things that looked like grasp problems were not: the raised gripper hid the cup from
the head camera on the 74 cm task table (fixed: `ready_above_cup` 0.05 m instead of
0.25), and stretch_mujoco's default scene object is a 500 g solid cylinder (a real cup
is ~10 g), which slips out. Lift checks shorter than the grasp point's distance to the
cup's top passed even when the cup stayed behind, because the fingers slid up it.

## The task scene

`stack_cups/stack_cups/sim_scene.py` builds it (roadmap 0.4); `sim.launch.py` writes it to
`~/.ros/stack_cups_scene.xml` and starts the sim with it. The robot starts at the origin
facing +x, with its arm side (-y) toward the table:

- **Table:** 1.9 × 0.76 m, 0.74 m high, its near edge 0.55 m from the robot.
- **Cups:** 6 tapered red cups standing upright. Five are within reach from the start side;
  one is only reachable from the far side, to test going around the table. Their sizes come
  from the parameter files. Each cup collides as 20 thin wall boxes and a base disk, and is
  drawn as one mesh (drawing the boxes made camera frames about 5× slower).
- **Stacking area:** blue tape on the table's +x end.
- **Room:** walls and four boxes of furniture, so the lidar map has features to localize on.

Check the cups stay put without ROS: `python3 -m stack_cups.sim_scene --check`
(`--cups pyramid`, `--seed 4`, `--out file.xml` also work).

## Navigation in the sim

The starter package `parcs_stretch_nav2` runs Nav2 with AMCL on a saved map (roadmap 0.7,
0.8). `stack_cups/maps/sim_task_room` is a slam_toolbox map of the task scene. The lidar
(about 0.2 m up) sees only the table's legs, so the table top is drawn into the map as
occupied (`sim/draw_table_on_map.py`); otherwise Nav2 plans paths under the table and the
robot's mast hits it. (The starter's WVH setup uses a keepout map for the same reason.)

Run these from `~/ws/src/cup-stacking-stretch-project`, with the sim in terminal 1
(`ros2 launch stack_cups sim.launch.py use_mujoco_viewer:=false`).

**Navigate:**

```bash
ros2 launch stack_cups sim_nav.launch.py     # the starter's Nav2, set up for the sim
python3 sim/nav_check.py                     # stows the arm, then drives to 3 goals
```

In the sim, Nav2 reached all three goals: the stacking area (10 s), the far side of the
table (50 s, around the table), and back to the start (72 s). By the sim's true pose the
robot ended 23-32 cm and at most 6° from each goal: Nav2 stops within 25 cm of where AMCL
thinks it is, and AMCL was 7-18 cm off. Getting closer is find_cup's SQUARE step (roadmap
1.3b). `sim_nav.launch.py` caps Nav2 at 0.1 m/s and 0.25 rad/s in the sim: the sim stamps
its lidar scans with wall time when they are sent, and at the starter's speeds (0.26 m/s,
1 rad/s), now that the sim base really follows them, AMCL ended 1-2.5 m off.

Pick a cup after driving there with Nav2 (Nav2 running):

```bash
ros2 run stack_cups find_cup --ros-args --params-file $(ros2 pkg prefix --share stack_cups)/config/sim.yaml \
  -p grasp:=true -p navigate:=true -p nav_goal_x:=0.2 -p nav_goal_y:=0.0 -p nav_goal_yaw:=0.0
```

Use `sim_nav.launch.py` in the sim, not the starter's `navigation.launch.py use_sim_time:=true`:

- The sim publishes `/clock` but stamps its scans, odometry and TF with wall time, so Nav2
  has to run on wall time. With `use_sim_time:=false`, the starter's file starts the real
  robot's driver and lidar.
- The starter's remap of Nav2's `/cmd_vel` to the driver's `/stretch/cmd_vel` is commented
  out, so the base never moves. The real driver also listens only on `/stretch/cmd_vel`;
  on the robot, `robot_nav.launch.py` adds the remap (see
  [First runs on the real robot](#first-runs-on-the-real-robot)).
- The sim's base used to reach only about a quarter of the commanded speed (a wheel gear
  the sim driver left out; fixed in `stretch_mujoco.patch`). `sim_nav.launch.py` still
  gives Nav2's progress check 30 s instead of 10 s and keeps it from commanding crawl
  speeds; with the fix that may no longer be needed (roadmap 1.3).
- It uses the starter's `nav2_params.yaml`. The starter's default, `nav2_voxel_params.yaml`,
  needs the spatio-temporal voxel layer plugin
  (`sudo apt install ros-humble-spatio-temporal-voxel-layer`).

Stow the arm before driving (`ros2 service call /stow_the_robot std_srvs/srv/Trigger`): in
the sim's start pose the gripper sticks out 0.5 m on the arm side, just under the table top,
and catches the table legs. `nav_check.py` and `map_sim_scene.py` do this first.

**Map the scene again** (after changing the room or the furniture):

```bash
ros2 launch parcs_stretch_nav2 offline_mapping.launch.py use_sim_time:=true use_rviz:=false
python3 sim/map_sim_scene.py      # stows the arm, drives once around the table
ros2 run nav2_map_server map_saver_cli -f stack_cups/maps/sim_task_room \
    --ros-args -p use_sim_time:=true
python3 sim/draw_table_on_map.py stack_cups/maps/sim_task_room.yaml
```

Then rebuild `stack_cups` so the new map is installed.

## Carrying a cup to the stacking area

`carry_to_stack` (roadmap task 2) starts with a cup in the gripper, held out on the arm in
the carry pose where task 1 leaves it, and ends parked next to the taped stacking area: the
base parallel to the tape, and the cup on the line through the taped area's center that the
arm reaches along. Task 4 places from there.

In the sim (run these from `~/ws/src/cup-stacking-stretch-project`), task 1 then task 2:

```bash
ros2 launch stack_cups sim.launch.py use_mujoco_viewer:=false     # terminal 1
ros2 launch stack_cups sim_nav.launch.py                           # terminal 2: Nav2
ros2 launch stack_cups find_cup.launch.py config:=sim grasp:=true show_windows:=false  # terminal 3
ros2 launch stack_cups carry_to_stack.launch.py config:=sim        #   carry it to the tape
python3 sim/carry_check.py                                         #   where it really ended up
```

To test task 2 on its own, `python3 sim/handoff_cup.py` instead of `find_cup` puts a cup in
the gripper with fixed arm moves (no perception; the cup's position comes from the scene),
in task 1's carry pose: wrist straight, the cup about 0.4 m out on the arm side, 5 cm above
the table top. Run it right after starting the sim, with the robot still at its start pose.
It held the cup on the first try in 24 of 25 sim runs, and tries up to 3 times.

Phases (each logged as it starts):

1. **START:** camera, TF, odometry and joint states; a cup must be in the gripper.
2. **LOCALIZE** (2.2): if AMCL has no pose yet, it gets `start_pose` (where the robot was
   when its driver started) combined with the odometry since then. No clicking in RViz.
3. **NAVIGATE** (2.3-2.5): Nav2 to `stacking_pose`. While carrying, Nav2's outline of the
   robot includes the arm and the cup (from TF), so its paths keep them clear of obstacles;
   afterwards it goes back to the stowed 0.22 m circle. If the cup falls out or the gripper
   lets go, the robot stops at once.
4. **FIND_TAPE** (2.1): the head looks where the tape should be. The depth points on the
   blue pixels give the table's height and keep only the blue blobs lying flat on it; every
   pixel of those is then moved onto the table plane along its camera ray, and the
   rectangle around them gives the taped area's center, size and the direction of its
   edges (`tape.py`). Only the tape's corners are needed, so the cup in the gripper may
   hide part of it. On the robot only ~3% of the tape's pixels had a depth point of their
   own; from those alone it read 0.51-0.93 m long frame to frame, from the plane within
   2 mm. The tape colour (`tape_*`) must match the real tape: the lab's is pale blue
   (robot.yaml). A failed carry saves its last frame in `~/stack_cups_logs/tape_misses/`.
5. **SQUARE** (2.6): turn in place until the base is parallel to the tape's edge. Nav2 stops
   up to ~25 cm off, also sideways, so if the area's center is not about `reach_target` of
   arm extension away, the base sidesteps (turn 90°, drive, turn back) and squares up
   again. The cup swings through a quarter circle behind the base on the arm side.
6. **ALIGN** (2.6): drive along the table until the cup is within the wrist yaw's reach of
   the line through the area's center, then turn the wrist to put it on the line (as
   `find_cup` lines up with a cup), measuring the tape fresh (stopped, head pointed at it)
   before each drive and after the turn. The wrist turns about a vertical axis, so the cup
   stays upright; it ends turned at most `max_yaw`.

Then `[DONE]` with how far the cup is from the center's line and the arm extension that
reaches the center (exit code 0 only on DONE). Stops (Ctrl+C, `/stack_cups/stop`, the
runstop) work as in `find_cup` and also cancel the Nav2 goal. The gripper keeps squeezing the
cup: the driver's `/stop_the_robot` would relax it, so it is not called while holding one.

Parameters (`params.CARRY`, in `config/sim.yaml` and `robot.yaml`; `carry_steps`,
`step_confirm` and `require_cup` can also be given to the launch file). The base moves,
turns, wrist yaw, measuring, tape colour and Nav2 time limit use `find_cup`'s values
(`v_max`, `w_max`, `align_tol`, `use_wrist_yaw`, `max_yaw`, `samples`, `tape_hue_min`,
`nav_timeout`, ...).

| Parameter | Sim | Meaning |
|---|---|---|
| `carry_steps` | `all` | Run only these steps: any of `localize,navigate,find_tape,square,align` |
| `start_pose`, `loose_cups_pose`, `stacking_pose` | map `[x, y, yaw]` | Named poses on the map (2.2); `loose_cups_pose` is for task 1.3 |
| `poses_checked` | `true` (robot: `false`) | The poses were measured on this map; until then `navigate` refuses to run |
| `robot_radius`, `carry_margin` | `0.22`, `0.05` m | Nav2's outline: the stowed base, and the room around the cup while carrying |
| `held_min`, `grip_tol` | `0.05`, `0.05` | A cup is held if the fingers stopped `held_min` short of closed; it is lost if they close that far, or open by `grip_tol` |
| `tape_head_pan`, `tape_head_tilt` | `-1.2`, `-0.7` rad | Where the head looks for the tape first |
| `tape_search_pans` | `[-0.8, -0.4, -1.6, -2.0, -2.4]` rad | More head pans to try, in order, if the tape is not in view |
| `tape_max_spread` | `0.01` m (robot `0.03`) | A tape measurement counts only if its samples agree this closely |
| `tape_length`, `tape_width`, `tape_size_tol` | `0` = off (robot `0.50` x `0.39`, `0.06` m) | The taped area's outer size: SQUARE and FIND_TAPE's last looks use only frames that see all of it |
| `tape_search_out`, `tape_search_z` | `0` = off, `0.73` m (robot `0.75`, `0.73`) | Before the tape is seen, tilt the head at each search pan to look at the table this far out on the arm side (else `tape_head_tilt`) |
| `tape_far_x`, `tape_near_x` | `0` = off, `0.5` m (robot `0.65`, `0.45`) | A tape farther along the table than `tape_far_x` (or one whose center keeps moving) is first driven to `tape_near_x` away before squaring up |
| `tape_square_tol`, `tape_square_tries` | `0.02` rad, `5` | Parallel enough to the tape, and turns to get there |
| `w_decel` | `0.5` | How hard turns slow down near the target heading (`w_max`, `w_min` are `find_cup`'s) |
| `reach_target`, `reach_tol` | `0.31`, `0.12` m | Arm extension that should reach the area's center from where the robot parks; sidestep if it is off by more than `reach_tol` |
| `max_reach` | `0.5` m | Most arm extension the area's center may need in the end |

In the sim (by `sim/carry_check.py`, against the scene), with task 1 merged (the sim base at
its full speed, ALIGN finishing with the wrist): 2 of 2 normal starts parked with the cup
within 0.5 cm of the line through the taped area's center and the base within 0.7° of the
tape's edge, still holding the cup, in 26-31 s. Before the merge (the sim base at a third of
the commanded speed, ALIGN by base drives only), all 7 runs did: 3 normal starts, a start
turned 90° away, a goal 20 cm too far from the table, and 2 forced sidesteps (70 s, 110 s
with a sidestep); opening the gripper while Nav2 drove stopped the robot at once
(`[FAILED] lost the cup while driving`), and `/stack_cups/stop` stopped it with the cup still
held. Nav2 stops about 25 cm short; the camera does the rest. After the merge, base drives
alone ended 1-3 cm off and ALIGN failed in 2 of 2 runs, hence the wrist.

When the cups and the taped area are on the same table, Nav2 is not needed: after task 1
(`[DONE] carrying the cup`), the base is already parallel to that table's edge, so
`carry_steps:=find_tape,square,align` finds the tape (the head searches along the table),
squares up to its edge and drives along the table until the cup lines up with its center.
ALIGN drives by odometry, without obstacle avoidance: keep the floor along the table clear.

Do not runstop the robot between the tasks: the wrist motors go limp and the wrist droops
with the cup (on the robot to pitch -1.38). START then stops with "the wrist is not in
task 1's carry pose". To level it again, hold the cup and run:

```bash
ros2 action send_goal /stretch_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory \
  "{trajectory: {joint_names: [joint_wrist_pitch, joint_wrist_roll, joint_wrist_yaw], points: [{positions: [0.0, 0.0, 0.0], time_from_start: {sec: 3}}]}}"
```

On the real robot: run Nav2 with `ros2 launch stack_cups robot_nav.launch.py` (step 5 of
[First runs on the real robot](#first-runs-on-the-real-robot)), measure `start_pose` and
`stacking_pose` on the WVH map (drive there and read
`ros2 run tf2_ros tf2_echo map base_link`), set `poses_checked: true`, and check the
gripper values (`held_min`, `grip_tol`) like the other "verify" values in `robot.yaml`.

## Tests

```bash
cd ~/ws && colcon test --packages-select stack_cups && colcon test-result --verbose
cd ~/ws/src/cup-stacking-stretch-project/stack_cups && python3 -m pytest test   # faster
```

- `test_perception_geometry.py`: `perception.py` on a synthetic color + depth image of a
  cup on a table (ray-cast, so the true answers are known): red mask, depth units,
  projection, cup location, table top and edge, and every case where reach planning must
  refuse.
- `test_motion.py`: the motion math.
- `test_config.py`: `sim.yaml` and `robot.yaml` set every parameter in `params.py` with the
  right types, and the robot file is slower and has no sim-only workarounds.
- `test_sim_scene.py`: cup geometry, layouts, and (with MuJoCo installed) that the scene
  compiles, each cup is drawn as one mesh, and the cups stay put upright and as a pyramid.
- `test_tape.py`: `tape.py` on synthetic color + depth images of a taped area on a table:
  its center, the direction of its edges and its size, tilted areas, part of the tape
  hidden, no tape in view.
- `test_carry.py`: map poses from odometry, the carry outline, holding and losing the cup,
  pointing the head.
- Lint: `flake8` (settings in `test/flake8.ini`) and `pep257` (a few docstring style rules
  relaxed in `test_pep257.py`).

Not covered yet: images from the real robot (record some on its first runs) and pyramid
spot detection (4.2).

## Simulator patches

`sim/patches/` holds fixes to the simulator packages and the starter package.
`apply_patches.sh` applies them (setup step 5); `apply_patches.sh --revert` undoes them.
Rebuild `stretch_simulation` and `parcs_stretch_nav2` after either. They were made against
`stretch_mujoco` commit `d107e09` (main), `stretch_ros2` commit `73decc6` (humble) and
`parcs_stretch_nav2_WVH` commit `272180f`.

**`stretch_mujoco.patch`** (the simulator):

| Problem | Fix | Measured |
|---|---|---|
| Every camera frame drew the lidar's 361 site spheres | Don't draw sites in camera images or the viewer (turn them back on in the viewer under Rendering) | head camera frame: 192 ms → 8 ms |
| The 360-ray lidar was recomputed on every 2 ms physics step, but is only read at 15 Hz | Compute sensors at 30 Hz of sim time | physics step ~17× cheaper |
| Physics pacing lost every sleep overshoot, and state was exchanged with the ROS side on every step | Pace against a running schedule; exchange state at 100 Hz | with the rows above: 0.003× → 1.0× real time (headless, head camera) |
| Rendering a camera frame held the physics lock, so frames slower than the camera rate (30 Hz) stalled physics | Hold the lock only while copying the scene; render outside it | task scene: 0.55× → 1.0× real time; slow frames now lower the camera rate instead |
| The ROS side and the sim process both edit the shared command record, without a common lock | Share one lock | lost commands: 1 in 60 → 0 in 100 |
| "Move the base 0 m" (sent for 1 s after `cmd_vel` stops) drove the base backward | Treat it as a stop | no more backward creep |
| The wheel actuators have gear 3, but the wheel speed was sent as the control without it, and `ctrlrange` ±6 capped the base at ~0.09 m/s | Multiply by the gear and widen `ctrlrange` to fit | 4 s at 0.15 m/s: 0.039 → 0.134 m/s (0.30: 0.087 → 0.274, the rest is spin-up) |

With the base at full speed, `find_cup`'s sim drives use `v_max` 0.3 and `decel` 0.2
(were 0.15 and 0.1): a search plus pick-up 1.2 m away took 73.5 s before the fix, 48 s
after it, 40 s with the new speeds; ALIGN still lines up within 0.5 cm.

**`stretch_ros2.patch`** (the ROS driver):

- **Trajectory goals** (`/stretch_controller/follow_joint_trajectory`): every goal used to end
  `ABORTED` (a crash after the move), and the server counted a joint as arrived within 5 cm.
  Now a goal succeeds only once every joint has stopped within 5 mm (or the goal's
  `goal_tolerance`). Joints that sag under gravity (lift ~1 cm, wrist pitch ~5 mrad) are
  re-commanded until they get there.
- **Honest failures:** a joint that something stops (the gripper against a cup, the gripper on
  the table) fails with `<joint> blocked at ...` and keeps pushing only as hard as it did
  before the patch; the arm is never commanded past its target, so it can't shove a cup. A
  target past a joint limit fails too. The gripper succeeds when it stops, since stopping
  short means it is holding something.
- **Base joints:** `translate_mobile_base` / `rotate_mobile_base` in a trajectory now move the
  base by that distance/angle in position mode (they always failed before), and are refused
  with a message in navigation mode.
- **`cameras:=` launch option:** render only the listed cameras (default `all`).
- **`scene_xml:=` launch option:** load your own MuJoCo scene (`sim.launch.py` uses it).
- **`/scan`:** the sim published only `/scan_filtered`; it now publishes the same scan on
  `/scan` too, like the real robot. The starter's AMCL reads `/scan`.
- **`broadcast_map_tf:=` launch option** (default `True`, as before): the sim publishes a
  fixed `map` → `odom`. Turn it off when AMCL or SLAM provides it (`sim.launch.py` does).

Unchanged upstream behavior to know about: the driver runs trajectory goals on its only
thread, so `/stretch/joint_states`, TF and `cmd_vel` handling pause while a goal runs.

**`parcs_stretch_nav2.patch`** (the course starter package):

- `offline_mapping.launch.py` skips the real driver and lidar when `use_sim_time:=true`
  (as `navigation.launch.py` already does), and runs slam_toolbox on sim time.
- `simple_commander_demo.py` imported `parcs_parcs_stretch_nav2.robot_navigator` (doubled
  prefix) and failed as shipped; it now imports `parcs_stretch_nav2.robot_navigator`.

## Helper scripts (`sim/`)

| Script | What it does |
|---|---|
| `patches/apply_patches.sh` | Apply (or `--revert`) the patches |
| `check_camera.py` | Grab one camera frame, print brightness and red-pixel count, save it to `/tmp` |
| `debug_cup_depth.py` | Run the node's depth pipeline on one frame and print every step |
| `check_measure.py` | Measure the cup the way `find_cup` does, without moving, and say why an attempt fails |
| `check_robot_layer.py` | Check `CupRobot` on the running sim and measure the values `find_cup` needs (moves the base, then undoes it) |
| `nudge_base.py` | Drive the base an exact distance (to set up a start pose) |
| `clock_rate.py` | How fast the sim runs compared with real time |
| `map_sim_scene.py` | Stow the arm, then drive once around the task scene's table for mapping |
| `nav_check.py` | Stow the arm, navigate the task scene with Nav2 to 3 goals, and check where the robot ends up |
| `draw_table_on_map.py` | Draw the table top (invisible to the lidar) into a saved sim map as occupied |
| `handoff_cup.py` | Stand-in for task 1's pick-up: grab a loose cup with fixed arm moves and hold it in the carry pose |
| `carry_check.py` | After `carry_to_stack`: where the cup and base really are, against the scene's tape |
| `stretch_table_scene.py` | Standalone MuJoCo scene (no ROS): Stretch + square table |
| `cup_approach.py` | Standalone: random red cup on the table; robot drives around the table to it. `--face arm` is not reliable yet (the gripper can clip the table) |

Run the ROS ones after `source install/setup.bash` with the sim running; run the standalone
ones from the `sim/` folder with `python3 <script>`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `[FAILED] depth image looks broken` or the cup is never found in depth | The GPU renderer is not producing depth (common in VMs). Restart the sim with `export MUJOCO_GL=osmesa`. Check with `sim/debug_cup_depth.py`. |
| Camera window all black, `red pixels: 0` | The head is not looking at the cup. Keep `aim_head:=true` or adjust `head_pan`/`head_tilt`. |
| Node gets no images at all | The sim was launched without `use_cameras:=true` (`sim.launch.py` turns it on). |
| `package 'joint_state_publisher' not found` / `No module named 'control_msgs'` | Setup step 4. |
| `Permission denied` reading files during `colcon build` from a VM shared folder | Files are readable only by their owner on the host. On the Mac: `chmod -R go+rX <workspace>/src`. If the build fails, `ros2 run` silently runs the old installed version. |
| Sim far slower than real time (moves time out, ALIGN needs many nudges, camera FPS low) | Apply the simulator patches (setup step 5), rebuild, and run without the viewer (`use_mujoco_viewer:=false`). `python3 sim/clock_rate.py` shows the speed. |
| Every trajectory goal ends `ABORTED` with an empty error message | The simulator patches are not applied, or `stretch_simulation` was not rebuilt after applying them. |
| Nav2 never becomes active, or the costmaps log a missing plugin | In the sim, use `ros2 launch stack_cups sim_nav.launch.py`; on the robot, pass `params_file:=.../nav2_params.yaml` (see [Navigation in the sim](#navigation-in-the-sim)). |
| Nav2 logs `Failed to bring up all requested nodes. Aborting bringup.` after `failed to send response to /map_server/get_state (timeout)` | A ROS 2 Humble startup race (a service reply timed out while the nodes were starting). Stop the launch and start it again. |
| Viewer black/glitchy | Log in to Ubuntu on Xorg (not Wayland), enable GPU acceleration in the VM, give the VM more CPU cores, and use `use_mujoco_viewer:=false`. |

## Roadmap

Check items off here as they are finished. Items marked **(partial)** have working
code that still needs the improvements listed under them.

**Requirements**
- Build a flipped 3-2-1 pyramid: 6 red cups, rim down.
- Loose cups start upright, outside the stacking area.
- The stacking area is marked with blue tape.
- Must work in the MuJoCo sim and on the real Stretch.
- Real cup size is still unknown, so all cup measurements are parameters.
- Navigation uses the course starter package
  [`parcs_stretch_nav2`](https://github.com/NU-PARCS/parcs_stretch_nav2_WVH): Nav2 with
  AMCL localization on a saved map of WVH (plus a keepout map) and a Python
  `BasicNavigator` API (`goToPose`, `followWaypoints`, ...).

**Open item:** real cup dimensions (height, rim and base diameter). These set the grasp
height, base-row spacing and lift range. Put them in `config/robot.yaml` (and `sim.yaml`,
which also sizes the sim's cups).

### 0. Setup and shared work

- [x] **0.1 Split `cup_finder_controller.py` into reusable pieces**: `CupRobot` (on the
      starter's `HelloNode`: checked moves, odometry drives, stops), `HeadCamera` (frames and
      fresh measurements), `align_arm` (ALIGN for any target), `perception.py`.
- [x] **0.2 Parameter files for sim and real robot**: `config/sim.yaml` and
      `config/robot.yaml`, loaded with `find_cup.launch.py config:=sim|robot`. Sim-only
      workarounds are marked in `sim.yaml` and off in `robot.yaml`; all cup measurements are
      parameters (placeholder: a 16 oz cup, 12 cm tall, 9.5 cm rim).
- [ ] **0.3 Check the real robot's topics and frames** (partial)
  - Done: the differences between the drivers are listed in
    [First runs on the real robot](#first-runs-on-the-real-robot), and
    `check_interfaces` checks every topic, service, action, joint and frame we use; it
    passes on the sim.
  - Left: run `check_interfaces --nav` on the real robot.
- [x] **0.4 Sim scene for the full task**: `ros2 launch stack_cups sim.launch.py`; see
      [The task scene](#the-task-scene).
- [ ] **0.5 Tests** (partial)
  - Done: unit tests for `perception.py` on synthetic depth images, the config files, the
    sim scene, and pyramid spot math (the sim's pyramid layout); `colcon test` lint passes
    (lint settings relaxed for our style).
  - Left: tests on images saved from the sim and the real robot; tape detection tests
    come with 2.1.
- [x] **0.6 Real-robot safety**: speed caps, stop at any time (Ctrl+C, a topic, the
      runstop), step-by-step runs; see [Stopping and running step by step](#stopping-and-running-step-by-step).
- [x] **0.7 Add `parcs_stretch_nav2` to the workspace**: in the setup steps above; its
      `simple_commander_demo.py` import is fixed by the patch.
- [x] **0.8 Navigation in the sim**: the sim publishes `/scan` for AMCL, the starter's
      mapping launch runs on the sim (patch), `stack_cups/maps/sim_task_room` is a map of the
      task scene, and `ros2 launch stack_cups sim_nav.launch.py` runs the starter's Nav2 on
      it; see [Navigation in the sim](#navigation-in-the-sim).

### 1. Find the cup and pick it up

**Owner:** Hutch

- [x] **1.1 Detect loose cups** (`perception.find_cups` / `choose_cup`)
  - [x] Red thresholds are parameters (`red_hue_width`, `red_sat_min`, `red_val_min`,
    `red_min_area`).
  - [ ] Tune them, and the `tape_*` colour, on the robot in the lab's light
    (`show_windows` shows the mask).
  - [x] Ignore red cups inside the taped area: the tape's points form a polygon on the
    table; cups whose center is inside are placed (`ignore_taped`).
  - [x] Separate touching cups by depth: split a blob where its front surface bulges back
    between two cups (`split_min_rise`). Flat red points (table depth at blob edges) are
    not cups. Limit: a cup hidden straight behind another is not separated.
  - [x] Pick the closest loose cup, not the biggest red blob.
  - [x] Keep the target: the raised gripper hid it on the 74 cm table (`ready_above_cup`
    0.25 -> 0.05 m), and after the first measurement each attempt keeps the cup nearest
    its last position in odom (`track_radius`), so another cup cannot take its place.
- [x] **1.2 Search when no cup is in view** (SEARCH, in READY): turn the head
      (`search_pan_step` x `search_pan_steps` each way, then tilted up by
      `search_tilt_up`), then drive along the heading in `search_drive_step` stops up to
      `search_drive_max` each way (blind: robot.yaml allows only 0.4 m). A cup found off
      to the side is driven beside the arm. Sim: a cup 1.2 m ahead is found by the head
      and carried; with the head search off, the drive search finds it.
      Red things more than `pick_max_along` ahead or behind are not picked (robot.yaml
      1.2 m: a red thing 1.7 m behind, past the end of the table, was driven to). Depth
      for a red blob is cut from the depth image with the blob's box converted into
      depth pixels (`color_box_in_depth`): the robot's color and depth cameras differ in
      focal length, and the color box alone missed cups away from the image center.
- [x] **1.3 Drive to the cup's general area** (the `navigate` step, with `navigate:=true`):
      stow the arm (Nav2's footprint assumes it), then `BasicNavigator.goToPose` to
      `nav_goal_x/y/yaw` (map frame, arm side facing the table). Nav2 must be running
      (sim: `ros2 launch stack_cups sim_nav.launch.py`). With `nav_set_initial_pose` AMCL
      is first given `nav_init_x/y/yaw` (sim only; on the robot set it in RViz). Our
      cmd_vel stream pauses while Nav2 drives.
  - [ ] On the robot: save the goal pose near the cup table in the real map.
- [x] **1.3b Hand off from Nav2 to ALIGN** (the `square` step, `square_up`)
  - [x] Nav2 stops within 25 cm and 0.25 rad of its goal. SQUARE fits the table's near
    edge in depth (`perception.table_edge_line`) and turns in place (`turn_by`, odometry)
    until the base is parallel to it; if the edge is more than `edge_tol` from
    `edge_distance` (0.55 m), it turns to face the table, drives the difference, turns
    back and squares up again.
  - [x] Driver modes: position mode for arm and head moves, navigation mode for base
    moves, switched as needed (`switch_modes`).
  - Sim: started 1 m back and turned 60 deg, Nav2 to the near side (14 s), the edge was
    9.7 cm too far and 0.5 deg off; after SQUARE 0.554 m and +0.2 deg; then DONE carrying
    the cup (77.6 s in all).
  - [ ] Open: from the far side (Nav2 there in 83 s, squared from +13 deg) the one cup
    there stands 19 cm in from the edge, and the first reach knocked it over (it then
    measured 9.3 cm tall); the retries chased it out of reach. Needs a look at deep cups.
- [x] **1.4 Center the cup and line it up with the arm** (about ±1 cm; slow in the sim)
- [x] **1.5 Measure the cup and table, check the reach is safe**
  - [x] Cup height cross-check: the cup's highest red point above the table top, against
    `cup_height`; off by more than `cup_height_tol` (3 cm) warns, or fails with
    `cup_height_strict`. Sim: task cup 12.3 cm (12.0), default-scene cylinder 8.1 cm (8).
- [x] **1.6 Move the gripper to the cup**
  - [x] Grasp at a set height: `grasp_height` (0.06 m) above the measured table top. The
    measured center sat ~2.5 cm high (the camera sees the cup's top and inside more).
  - [x] Open only as wide as the cup needs before reaching (measured width +
    `grasp_open_margin` each side, at most `gripper_open`; `gripper_fit_*` maps a width
    to a finger position). The default scene's run C was blocked 3 cm short: with the
    fingers 14 cm apart and the wrist turned, a finger hit the box 6 cm from the red
    cylinder. Now it opens to +0.13 there and reaches; task cups still get +0.3.
  - [ ] On the robot: fit `gripper_fit_per_m` / `gripper_fit_offset` (robot finger units
    differ; 0 keeps `gripper_open`) and set `grasp_height` from the real cups.
  - [x] Reach `grasp_reach_past` past the measured center (robot 2.5 cm, sim 0). The
    camera sees only the near side of the cup; on the robot the fingers closed at its
    front and the cup slipped out.
- [ ] **1.7 Close the gripper by effort** (partial: closes in `gripper_step`s until the
      fingers stop on the cup or the effort rises `gripper_effort_rise` above what it read
      closing on air, then squeezes `gripper_squeeze` past that; holds a 20 g sim cup)
  - Robot: a 4-cup stack stopped the fingers (effort -54.8) and was carried to DONE; a
    single Solo cup gave way and was crushed flat with no contact found, hence the
    effort rise. Left: confirm `gripper_effort_rise` (8.0, a first guess; every closing
    step's effort is logged) and `gripper_squeeze` (0.02) with a single cup.
- [x] **1.8 Check the grasp worked**: the fingers must stop on something, then stay put
      while the lift rises `grasp_check_lift` (more than the grasp point's distance to
      the cup's top), and with `gripper_effort_rise` the effort must stay above what it
      reads closing on air. A reach blocked short of the cup fails too.
- [x] **1.9 Lift and retract into the carry pose** (the `carry` step): the lift rises
      until the cup's bottom is `carry_clearance` above the table, the arm pulls all the
      way in, the wrist stays level so the cup stays upright, and the run fails if the
      fingers close further on the way (the cup dropped).
  - [ ] Tuck the wrist (`carry_wrist_yaw`, 0 = straight for now): the cup then sits about
    0.4 m from the base center, outside Nav2's 0.22 m `robot_radius` (see 2.4). Grasp
    point vs yaw at the carry pose (sim, no cup): 0 -> 0.415 m, 1.57 -> 0.287 m, 2.2 ->
    0.197 m, 2.8 -> 0.129 m; 3.12 is blocked by the robot. With a cup in hand, yaw 2.0,
    2.2 and 2.5 each lost or jammed the cup during the tuck (fingers pushed open or
    closing on nothing), likely the cup hitting the arm or lift carriage it hangs next
    to. Next: see what it hits in the viewer, or carry straight and give Nav2 a larger
    footprint while carrying.
- [x] **1.10 Retry on a failed grasp**: a blocked reach, closing on nothing, a slip in
      the grasp check or a drop while carrying opens the gripper, pulls the arm in and
      repeats READY, ALIGN, REACH and CARRY, up to `grasp_tries` (3) attempts.

### 2. Drive to the stacking area with the cup

All of task 2 is in `carry_to_stack`; see
[Carrying a cup to the stacking area](#carrying-a-cup-to-the-stacking-area).

- [x] **2.1 Detect the blue tape**: `tape.locate_tape()` finds the taped area's center and
      the direction of its edges from color + depth, also with part of the tape hidden.
      Used only for the final approach; Nav2 gets the robot close.
- [x] **2.2 Know where the robot is**: AMCL gets its initial pose in code (`start_pose` +
      odometry), and the named poses (start, loose cups, stacking area) are in
      `config/*.yaml`.
  - [ ] Measure the poses on the WVH map (`robot.yaml` has placeholders).
- [x] **2.3 Plan and follow a path to the area**: Nav2 `NavigateToPose` to `stacking_pose`.
- [x] **2.4 Avoid obstacles**: while carrying, Nav2's outline of the robot includes the arm
      and the cup (measured from TF), and goes back to the 0.22 m circle afterwards.
- [x] **2.5 Check the cup is still held while driving**: the finger position (fingers
      closing on nothing, or the gripper opening) stops the robot at once.
  - [ ] Check the finger values on the real robot (gripper effort is another option).
- [x] **2.6 Park lined up with the stacking area**: square up to the tape's edge, then
      ALIGN until the cup is on the line through the taped area's center.
  - [ ] Line up with the next pyramid spot instead, once task 4 chooses spots (4.1-4.3):
        pass the spot's position where `carry_to_stack` now uses the area's center.

### 3. Flip the cup

- [ ] **3.1 Check the wrist can turn 180°**: check `joint_wrist_roll` limits in the URDF
      and on the real robot. If not, combine pitch and roll, or grasp at a roll angle
      that leaves room to turn.
- [ ] **3.2 Flip at the stacking area**: arm retracted and raised clear of the pyramid,
      just before placing.
- [ ] **3.3 Check the grip after flipping**: a flipped cup can slide toward its narrow
      end and fall out.
- [ ] **3.4 Test flipping on the real robot early**: riskiest step; the sim may not
      model a plastic cup slipping well.

### 4. Place the cup in the pyramid

**Owner:** Dan

- [x] **4.1 Define the 3-2-1 layout relative to the tape**
  - 3 base cups at fixed spots along one tape edge (spacing is a parameter).
  - 2 middle cups, each centered between two base cups.
  - 1 top cup, centered between the two middle cups.
- [ ] **4.2 See the current pyramid** (first implementation): detect red cups within the
      tape and match their positions and heights to the six expected spots. Validate this
      against the sim camera and real cups.
- [x] **4.3 Choose the next spot**: fill base, then middle, then top; upper rows are
      centered between the cups below.
- [ ] **4.4 Plan the placement** (first implementation uses `plan_reach`; needs sim and
      real validation)
  - Add the grasp-point-to-rim distance and a clearance margin.
  - Check the top cup is within the lift's range.
  - Upper rows need about ±1 cm accuracy.
- [ ] **4.5 Move above the spot and lower slowly** (first implementation is in `place_cup`;
      validate clearance and motion in the sim)
- [ ] **4.6 Release and back away** (first implementation is in `place_cup`; validate the
      cup stays seated)
- [ ] **4.7 Check the placement** (first implementation checks camera occupancy; validate
      false positives and cup movement in the sim)
- [ ] **4.8 Loop for the next cup** until all 6 are placed.
