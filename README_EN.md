# BPi: BottlePick AI User Guide

**BPi (BottlePick AI)** is an intelligent bottle and can recycling robot project based on **ROS2 Humble, RoboMaster EP, YDLIDAR X3, Nav2, SLAM Toolbox, Fields2Cover, YOLO, and dual-camera visual recognition**. The system supports mapping, localization, autonomous navigation, full-coverage traversal, bottle and can recognition, upright bottle/can knockdown, fallen-object alignment and grasping, classified bottle/can drop-off, and voice feedback.

> Language: [中文](README.md) | **English**

---

## 1. Project Features

- RoboMaster EP chassis, robotic arm, gripper, and ToF module control;
- YDLIDAR X3 LiDAR-based mapping and navigation;
- 2D mapping with SLAM Toolbox;
- Map loading, AMCL localization, and path navigation with Nav2;
- Full-coverage path planning based on Fields2Cover concepts;
- Dual-camera object recognition:
  - external camera for upright bottles/cans;
  - onboard camera for fallen bottles/cans;
- YOLO11n-based beverage bottle and aluminum can detection models;
- Upright bottle/can knockdown, fallen horizontal object angle adjustment, and robotic-arm grasping;
- Classified drop-off for beverage bottles and aluminum cans;
- WonderEcho voice feedback module;
- BPi graphical UI for one-click launch, map display, camera display, mission control, and debugging.

---

## 2. Environment

This project was developed and tested with the following environment:

```text
JetPack 6.2.1
Ubuntu 22.04
ROS2 Humble
Python 3
RoboMaster EP
YDLIDAR X3
```

ROS2 Humble installation guide:

```text
https://docs.ros.org/en/humble/Installation.html
```

> Note: If a different ROS2 distribution or JetPack version is used, some dependency packages, driver interfaces, or compilation steps may need to be adjusted accordingly.

---

## 3. Repository Structure

Recommended repository structure:

```text
.
├── run/
│   ├── bpi_ui_v15.py
│   ├── integrated_coverage_bottle_node_v36.py
│   ├── usb_cam_node.py
│   └── other python scripts
│
├── modify/
│   ├── robomaster_ros/
│   └── ydlidar_ws/
│
├── params&map/
│   ├── my_nav2_params.yaml
│   ├── ydlidar_x3.yaml
│   ├── mapper_params_online_async.yaml
│   ├── my_map.yaml
│   ├── my_mapbak.pgm
│   ├── my_map_scn.yaml
│   ├── my_map_fixed3.pgm
│   └── tunemap_mix.py
│
├── datasets/
│   ├── lying bottle&can/
│   └── vertical bottle&can/
│
├── models/
│   ├── train.py
│   ├── lying bottle&can/
│   └── vertical bottle&can/
│
├── voiceModule/
│   ├── protocols.xlsx
│   └── CI1302_V00729_UART1_115200_2M.bin
│
└── SDKtest/
    ├── robo-ros/
    └── other sdk-to-ros test scripts
```

Directory description:

- `run/`  
  Main runtime directory of the project, including the BPi UI, main control program, external camera node, and other Python scripts.

- `modify/`  
  Modified low-level library files required by the project, including adapted files for RoboMaster ROS and the YDLIDAR driver.

- `params&map/`  
  Nav2, SLAM Toolbox, YDLIDAR parameter files, map files, and map preprocessing scripts.

- `datasets/`  
  Manually collected and annotated beverage bottle and aluminum can datasets.

- `models/`  
  YOLO11n training script, training configurations, and trained model files.

- `voiceModule/`  
  Voice prompt protocol table and trained firmware for the voice feedback module.

- `SDKtest/`  
  Test code used during migration from RoboMaster SDK control to ROS2-based control.

---

## 4. Dataset and Model Training

### 4.1 Dataset

The dataset was manually collected in Room C108, Xinnan Building, Ocean University of China. Roboflow was used to annotate beverage bottles and aluminum cans. Two datasets are included:

```text
datasets/lying bottle&can/
datasets/vertical bottle&can/
```

- `lying bottle&can/`: fallen beverage bottles and aluminum cans;
- `vertical bottle&can/`: upright beverage bottles and aluminum cans.

Each dataset contains approximately 500 images. The object categories include common campus beverage containers, such as:

```text
Laoshan mineral water
Laoshan Cola
Monster
Sprite
Coca-Cola
Oriental Leaf
Assam milk tea
```

### 4.2 Model Training

The detection models are trained based on **YOLO11n**. The training script is located at:

```text
models/train.py
```

Trained models, configuration files, and related training parameters are stored in:

```text
models/lying bottle&can/
models/vertical bottle&can/
```

- `lying bottle&can/`: model for fallen beverage bottles and aluminum cans;
- `vertical bottle&can/`: model for upright beverage bottles and aluminum cans.

The final models are integrated into the main control program. During full-coverage traversal, the robot performs real-time target recognition and switches between knockdown, alignment, grasping, or drop-off procedures according to the target posture and category.

---

## 5. Dependency Setup

### 5.1 ROS2 Humble

Install ROS2 Humble first. Before running the project, source the ROS2 environment:

```bash
source /opt/ros/humble/setup.bash
```

If a custom ROS2 workspace is used, source the corresponding workspace as well:

```bash
source ~/your_ros2_ws/install/setup.bash
```

---

### 5.2 RoboMaster ROS

The ROS2 driver for RoboMaster EP is based on the official repository:

```text
https://github.com/jeguzzi/robomaster_ros
```

Follow the official repository instructions to install and build it.

This project provides several adapted low-level files. Before compilation, it is recommended to replace the original files in the RoboMaster ROS repository with the following files provided by this project:

```text
modify/robomaster_ros/chassis.py
modify/robomaster_ros/tof.py
```

The purpose of these modifications includes:

- optimizing `base_link` frame information publishing;
- improving timestamp alignment;
- enabling and adapting the ToF distance module.

This project uses **RNDIS** as the default connection mode for RoboMaster EP. If the network interface cannot be detected or the chassis cannot be connected, check the RoboMaster EP network configuration and device IP settings. If RNDIS is unstable, AP or STA mode can also be used.

---

### 5.3 YDLIDAR X3

The YDLIDAR X3 driver can be installed according to the Yahboom tutorial:

```text
https://www.yahboom.com/study/YDLIDAR-X3
```

Extraction code:

```text
njk9
```

The original `x3_ydlidar_launch.py` does not include the TF publishing configuration required by this project. Therefore, it is recommended to replace it with:

```text
modify/ydlidar_ws/x3_ydlidar_launch.py
```

The adapted parameter file is also provided:

```text
params&map/ydlidar_x3.yaml
```

After replacement, rebuild the YDLIDAR workspace.

---

### 5.4 SLAM Toolbox

SLAM Toolbox is used for 2D mapping. This project uses `online_async_launch.py` for online mapping.

The parameter file adapted for the RoboMaster EP chassis and YDLIDAR X3 is:

```text
params&map/mapper_params_online_async.yaml
```

When launching SLAM Toolbox, pass this file through the `slam_params_file` parameter.

---

### 5.5 Nav2

Nav2 is used for map loading, robot localization, path planning, and navigation control.

Official repository:

```text
https://github.com/ros-navigation/navigation2
```

This project mainly uses:

- `nav2_map_server`: map saving;
- `nav2_bringup`: map loading and navigation system startup;
- `amcl`: localization on a known map;
- `controller_server`, `planner_server`, and `bt_navigator`: navigation execution.

Map files and parameter files used in the demonstration environment include:

```text
params&map/my_mapbak.pgm
params&map/my_map.yaml
params&map/my_nav2_params.yaml
```

---

### 5.6 Fields2Cover

Fields2Cover is used for full-coverage path planning.

Official repository:

```text
https://github.com/Fields2Cover/Fields2Cover
```

The core coverage-planning logic has been integrated into the main program:

```text
run/integrated_coverage_bottle_node_v36.py
```

Note: the coverage planner uses the processed map:

```text
params&map/my_map_fixed3.pgm
params&map/my_map_scn.yaml
```

The map preprocessing script is:

```text
params&map/tunemap_mix.py
```

---

### 5.7 Voice Module

This project uses the **WonderEcho** voice module for voice feedback.

Resource link:

```text
https://pan.baidu.com/s/1-bUNjWnHrA3lZrQDBPCsew
```

Extraction code:

```text
eecc
```

A set of customized voice prompts was built and burned into the firmware. Related files are located in:

```text
voiceModule/
```

Including:

```text
voiceModule/protocols.xlsx
voiceModule/CI1302_V00729_UART1_115200_2M.bin
```

The voice module is integrated into the main runtime procedure. The robot plays voice prompts when starting the task, detecting a target, executing grasping, moving to the recycling area, and completing the task. This improves user experience and helps debugging.

---

### 5.8 SDK Test and Migration

During the early stage of the project, RoboMaster SDK was used. Since RoboMaster SDK does not directly support the ROS2 environment, the control logic was later migrated to the RoboMaster ROS framework to support SLAM, Nav2, and the complete ROS2 system.

Related test code is stored in:

```text
SDKtest/
```

It includes:

- chassis node control tests;
- camera node control tests;
- distance module tests;
- SDK-to-ROS2 interface migration tests.

The directory:

```text
SDKtest/robo-ros/
```

stores the debugged ROS node control code.

In addition:

```text
run/usb_cam_node.py
```

is used as the external USB camera node in the final main program.

---

## 6. Quick Start for Users

If map files and parameter files are already available, general users are recommended to run the project through the graphical UI.

Enter the main runtime directory:

```bash
cd run
```

Run:

```bash
python3 bpi_ui_v15.py
```

After the UI starts, follow the interface instructions:

1. Start the chassis, LiDAR, camera, and Nav2 modules;
2. Wait until the map is displayed correctly;
3. Perform 2D Estimate initial pose calibration;
4. Start BPi algorithm planning;
5. Wait for the coverage path to be generated;
6. Click the start button or send `G` to begin the complete task procedure.

> If no available map file exists, run the SLAM mapping, map saving, and map preprocessing procedure first. See [8. SLAM Mode](#8-slam-mode).

---

## 7. Debug Mode: Navigation

Navigation mode is used for localization, navigation, coverage traversal, visual recognition, grasping, and drop-off on an existing map. This mode is mainly intended for developers to tune parameters, test functions, and optimize performance.

It is recommended to run the following commands in separate terminals in order.

### 7.1 Start YDLIDAR

```bash
ros2 launch ydlidar_ros2_driver x3_ydlidar_launch.py
```

### 7.2 Start RoboMaster Driver

```bash
ros2 launch robomaster_ros main.launch model:=ep conn_type:=rndis tof_0:=true tof.enabled:=true
```

### 7.3 Start Nav2

Modify the `map` and `params_file` paths according to the actual project directory.

```bash
ros2 launch nav2_bringup bringup_launch.py \
  use_sim_time:=False \
  map:="/params&map/my_map.yaml" \
  params_file:="my_nav2_params.yaml" \
  use_composition:=False
```

If running outside the project directory, use absolute paths:

```bash
ros2 launch nav2_bringup bringup_launch.py \
  use_sim_time:=False \
  map:="/home/jetson/Desktop/BPi/params&map/my_map.yaml" \
  params_file:="/home/jetson/Desktop/BPi/params&map/my_nav2_params.yaml" \
  use_composition:=False
```

### 7.4 Start RViz

```bash
ros2 run rviz2 rviz2 -d $(ros2 pkg prefix nav2_bringup)/share/nav2_bringup/rviz/nav2_default_view.rviz
```

Use **2D Pose Estimate** in RViz to set the initial pose.

### 7.5 Start External USB Camera

Enter the `run/` directory and run:

```bash
python3 usb_cam_node.py
```

Or use an absolute path:

```bash
python3 /home/jetson/Desktop/BPi/run/usb_cam_node.py
```

### 7.6 Start Main BottlePick Node

Enter the `run/` directory and run:

```bash
python3 integrated_coverage_bottle_node_v36.py --ros-args \
  -p dropoff_x:=-6.4 \
  -p dropoff_y:=1.15 \
  -p dropoff_yaw:=3.1416 \
  -p can_dropoff_x:=-6.4 \
  -p can_dropoff_y:=3.5 \
  -p can_dropoff_yaw:=3.1416 \
  -p grab_required_aligned_frames:=1 \
  -p coverage_grid_axis:=col \
  -p coverage_op_width:=0.25 \
  -p coverage_endpoint_trim_m:=0.20 \
  -p coverage_cell_erosion_m:=0.30 \
  -p coverage_swath_min_clearance_m:=0.30 \
  -p coverage_grid_min_segment_m:=0.50 \
  -p coverage_inner_obstacle_keepout_m:=0.55 \
  -p coverage_near_obstacle_min_clearance_m:=0.60
```

After the main program starts, it first generates the coverage path. When path generation is complete, press:

```text
G
```

to start the navigation, recognition, grasping, and classified drop-off task.

---

## 8. SLAM Mode

SLAM mode is used for mapping a new field.

It is recommended to run the following commands in separate terminals in order.

### 8.1 Start RoboMaster Driver

```bash
ros2 launch robomaster_ros main.launch model:=ep conn_type:=rndis
```

### 8.2 Start SLAM Toolbox

```bash
ros2 launch slam_toolbox online_async_launch.py \
  use_sim_time:=false \
  slam_params_file:=mapper_params_online_async.yaml
```

If the parameter file is not in the current directory, use an absolute path:

```bash
ros2 launch slam_toolbox online_async_launch.py \
  use_sim_time:=false \
  slam_params_file:="/home/jetson/Desktop/BPi/params&map/mapper_params_online_async.yaml"
```

### 8.3 Start YDLIDAR

```bash
ros2 launch ydlidar_ros2_driver x3_ydlidar_launch.py
```

### 8.4 Start Keyboard Teleoperation

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

### 8.5 Start RViz

```bash
rviz2
```

Observe the mapping process in RViz and use the keyboard to control the robot to scan the field.

### 8.6 Save Map

After mapping is complete, run:

```bash
ros2 run nav2_map_server map_saver_cli -f ./my_map
```

This command generates:

```text
my_map.pgm
my_map.yaml
```

After saving the map, use the following script if coverage-planning preprocessing is required:

```text
params&map/tunemap_mix.py
```

It generates `my_map_fixed3.pgm` and `my_map_scn.yaml`.

---

## 9. Recommended Launch Order

To avoid errors caused by an incomplete TF tree, unpublished LiDAR data, or inactive Nav2 components, the recommended launch order is:

```text
1. Start RoboMaster driver
2. Start YDLIDAR driver
3. Start external USB camera
4. Start Nav2
5. Perform 2D Pose Estimate
6. Start integrated_coverage_bottle_node_v36.py
7. Wait for coverage path generation
8. Press G to start the task
```

When using the UI, the above steps are encapsulated in `run/bpi_ui_v15.py`, so general users do not need to execute all commands manually.

---

## 10. Useful Commands

### Check TF connection

```bash
ros2 run tf2_ros tf2_echo map base_link
```

Normally, the following TF chain should exist:

```text
map -> odom -> base_link
```

### Generate TF tree

```bash
ros2 run tf2_tools view_frames
```

### Check AMCL lifecycle state

```bash
ros2 lifecycle get /amcl
```

The normal state should be:

```text
active [3]
```

If AMCL is inactive, activate it manually:

```bash
ros2 lifecycle set /amcl activate
```

### Check LaserScan

```bash
ros2 topic echo /scan
```

### Check external camera topic

```bash
ros2 topic echo /external_cam/image
```

### Check map topic

```bash
ros2 topic echo /map
```

---

## 11. Troubleshooting

### 11.1 RoboMaster cannot connect through RNDIS

If RoboMaster cannot be connected through RNDIS, check:

- whether the USB network interface is recognized;
- whether the RoboMaster IP configuration is correct;
- whether the Jetson network interface is enabled;
- whether there is an IP conflict.

If RNDIS is still unstable, try switching RoboMaster to AP or STA mode.

---

### 11.2 AMCL is inactive

If `/initialpose` has been published but the robot pose does not update on the map, check:

```bash
ros2 lifecycle get /amcl
```

If the state is:

```text
inactive [2]
```

Run:

```bash
ros2 lifecycle set /amcl activate
```

If necessary, wait for a short period and run the command again.

---

### 11.3 FastDDS shared memory error

If FastDDS shared memory errors occur, stop all ROS2 processes and run:

```bash
rm -f /dev/shm/fastrtps_*
rm -f /dev/shm/sem.fastrtps_*
```

---

### 11.4 Clean remaining ROS processes

If the program exits abnormally, clean remaining processes:

```bash
pkill -f ros2
pkill -f nav2
pkill -f amcl
pkill -f map_server
pkill -f controller_server
pkill -f planner_server
pkill -f bt_navigator
pkill -f ydlidar
pkill -f robomaster
pkill -f usb_cam_node.py
pkill -f integrated_coverage_bottle_node
```

---

## 12. Notes

- Before running, make sure RoboMaster EP, YDLIDAR X3, USB camera, and WonderEcho voice module are correctly connected.
- All main Python programs are located in the `run/` directory.
- When running commands, pay attention to special characters or spaces in file paths. Use quotation marks when necessary.
- If the map is changed, SLAM mapping, map preprocessing, and Nav2 parameter checking should be repeated.
- If the field or obstacle layout changes, coverage path parameters and Nav2 costmap parameters may need to be adjusted.
- For the final demonstration, it is recommended to run:

```bash
cd run
python3 bpi_ui_v15.py
```

This UI encapsulates chassis driver startup, LiDAR driver startup, external camera startup, Nav2 startup, initial pose setting, main program launch, and mission start.
