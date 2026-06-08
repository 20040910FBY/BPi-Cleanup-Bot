# BPi: BottlePick AI User Guide

BPi（BottlePick AI）是一个基于 **ROS2 Humble、RoboMaster EP、YDLIDAR X3、Nav2、SLAM Toolbox、Fields2Cover、YOLO 与双摄像头视觉识别** 的智能瓶罐回收机器人项目。系统能够完成场地建图、定位导航、全覆盖遍历、瓶罐识别、竖瓶罐撞倒、倒地瓶罐对准夹取、饮料瓶/易拉罐分类投放以及语音播报等功能。

Language: **中文** | [English](README_EN.md)

---

## 1. Project Features

- RoboMaster EP 底盘、机械臂、夹爪与 ToF 模块控制；
- YDLIDAR X3 激光雷达建图与导航；
- SLAM Toolbox 二维建图；
- Nav2 地图加载、AMCL 定位与路径导航；
- Fields2Cover 全覆盖路径规划；
- 双摄像头目标识别：外置摄像头识别竖立瓶/罐，内置摄像头识别倒地瓶/罐；
- 基于 YOLO11n 的饮料瓶与易拉罐检测模型；
- 竖立瓶/罐撞倒、倒地横瓶/罐角度调整、机械臂夹取；
- 饮料瓶与易拉罐分类投放；
- WonderEcho 语音播报模块；
- BPi 图形化 UI 一键启动、地图显示、摄像头画面显示与任务控制。

---

## 2. Environment

本项目基于以下环境开发与测试：

```text
JetPack 6.2.1
Ubuntu 22.04
ROS2 Humble
Python 3
RoboMaster EP
YDLIDAR X3
```

ROS2 Humble 安装可参考官方文档：

```text
https://docs.ros.org/en/humble/Installation.html
```

> Note: 如果使用其他 ROS2 版本或不同 JetPack 版本，部分依赖包、驱动接口或编译方式可能需要对应调整。

---

## 3. Repository Structure

推荐项目目录结构如下：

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

目录说明：

- `run/`  
  项目主运行目录，包含 BPi UI、主控制程序、外置摄像头节点等 Python 代码。

- `modify/`  
  存放需要替换或修改的底层库代码，包括 RoboMaster ROS 和 YDLIDAR 驱动的适配文件。

- `params&map/`  
  存放 Nav2、SLAM Toolbox、YDLIDAR、地图文件和地图预处理脚本。

- `datasets/`  
  存放人工采集并标注的饮料瓶和易拉罐数据集。

- `models/`  
  存放 YOLO11n 训练代码、训练参数和训练后的模型文件。

- `voiceModule/`  
  存放语音播报模块协议表和训练烧录后的固件模型。

- `SDKtest/`  
  存放从 RoboMaster SDK 迁移到 ROS2 过程中的测试代码。

---

## 4. Dataset and Model Training

### 4.1 Dataset

本项目在中国海洋大学信南楼 C108 进行人工拍摄，并使用 Roboflow 工具对饮料瓶和易拉罐进行人工标注。数据集分为两套：

```text
datasets/lying bottle&can/
datasets/vertical bottle&can/
```

其中：

- `lying bottle&can/`：倒地饮料瓶和易拉罐数据集；
- `vertical bottle&can/`：竖立饮料瓶和易拉罐数据集。

每套数据集约 500 张图片，类别包含中国海洋大学校园场景中常见的饮料瓶与易拉罐，例如：

```text
崂山矿泉水
崂山可乐
魔爪
雪碧
可口可乐
东方树叶
阿萨姆奶茶
```

### 4.2 Model Training

本项目基于 **YOLO11n** 作为基础模型进行训练。训练代码位于：

```text
models/train.py
```

训练后的模型、配置文件和相关训练参数分别存放在：

```text
models/lying bottle&can/
models/vertical bottle&can/
```

其中：

- `lying bottle&can/` 对应倒地饮料瓶和易拉罐识别模型；
- `vertical bottle&can/` 对应竖立饮料瓶和易拉罐识别模型。

最终模型被集成到主控制程序中，用于机器人在遍历过程中实时识别目标，并根据目标姿态切换撞倒、对准、夹取或投放流程。

---

## 5. Dependency Setup

### 5.1 ROS2 Humble

请先安装 ROS2 Humble，并在每次运行项目前 source ROS2 环境：

```bash
source /opt/ros/humble/setup.bash
```

如果使用自定义 ROS2 工作空间，还需要 source 对应工作空间：

```bash
source ~/your_ros2_ws/install/setup.bash
```

---

### 5.2 RoboMaster ROS

RoboMaster EP 的 ROS2 驱动基于官方仓库：

```text
https://github.com/jeguzzi/robomaster_ros
```

请按照官方仓库说明完成安装与编译。

本项目对部分底层文件进行了适配修改。建议在编译前将原仓库中的以下文件替换为本项目提供的版本：

```text
modify/robomaster_ros/chassis.py
modify/robomaster_ros/tof.py
```

修改目的包括：

- 优化 `base_link` 坐标系相关信息发布；
- 改善时间戳对齐；
- 开启并适配 ToF 测距模块。

本项目默认使用 **RNDIS** 方式连接 RoboMaster EP。若出现无法读取网卡或无法连接底盘的情况，需要检查 RoboMaster EP 的网络配置和设备 IP 设置。若 RNDIS 连接不稳定，也可尝试切换 RoboMaster 到 AP 或 STA 连接模式。

---

### 5.3 YDLIDAR X3

YDLIDAR X3 驱动可参考亚博智能提供的资料安装：

```text
https://www.yahboom.com/study/YDLIDAR-X3
```

提取码：

```text
njk9
```

原始 `x3_ydlidar_launch.py` 中缺少本项目所需的 TF 发布配置，因此建议将其替换为：

```text
modify/ydlidar_ws/x3_ydlidar_launch.py
```

同时，本项目提供了适配参数文件：

```text
params&map/ydlidar_x3.yaml
```

替换后请重新编译 YDLIDAR 工作空间。

---

### 5.4 SLAM Toolbox

SLAM Toolbox 用于二维建图。本项目使用 `online_async_launch.py` 进行在线建图。

适配 RoboMaster EP 底盘和 YDLIDAR X3 雷达的参数文件为：

```text
params&map/mapper_params_online_async.yaml
```

运行 SLAM Toolbox 时需要通过 `slam_params_file` 参数传入该文件。

---

### 5.5 Nav2

Nav2 用于地图加载、机器人定位、路径规划与导航控制。

官方仓库：

```text
https://github.com/ros-navigation/navigation2
```

本项目主要使用：

- `nav2_map_server`：保存地图；
- `nav2_bringup`：加载地图并启动导航系统；
- `amcl`：基于已有地图进行定位；
- `controller_server`、`planner_server`、`bt_navigator`：完成导航执行。

本项目演示场景使用的地图文件和参数文件包括：

```text
params&map/my_mapbak.pgm
params&map/my_map.yaml
params&map/my_nav2_params.yaml
```

---

### 5.6 Fields2Cover

Fields2Cover 用于全覆盖路径规划。

官方仓库：

```text
https://github.com/Fields2Cover/Fields2Cover
```

本项目已将其核心覆盖路径规划逻辑集成到主程序中：

```text
run/integrated_coverage_bottle_node_v36.py
```

注意：覆盖路径规划使用的是经过处理后的地图：

```text
params&map/my_map_fixed3.pgm
params&map/my_map_scn.yaml
```

地图预处理脚本为：

```text
params&map/tunemap_mix.py
```

---

### 5.7 Voice Module

本项目使用幻尔 **WonderEcho** 语音模块进行语音播报。

资料链接：

```text
https://pan.baidu.com/s/1-bUNjWnHrA3lZrQDBPCsew
```

提取码：

```text
eecc
```

本项目构建了一套语音播报词，并完成固件训练与烧录。相关文件位于：

```text
voiceModule/
```

包括：

```text
voiceModule/protocols.xlsx
voiceModule/CI1302_V00729_UART1_115200_2M.bin
```

语音模块已集成到主程序运行流程中。机器人在开始运行、检测到目标、执行抓取、前往回收区以及任务结束等阶段会进行语音播报，以增强用户体验并便于调试。

---

### 5.8 SDK Test and Migration

夏季学期项目早期使用的是 RoboMaster SDK。由于 RoboMaster SDK 本身并不直接支持 ROS2 环境，因此后续为了适配 SLAM、Nav2 和完整 ROS2 系统，需要将 SDK 控制逻辑迁移到 RoboMaster ROS 框架下。

相关测试代码位于：

```text
SDKtest/
```

其中包含：

- 底盘节点控制测试；
- 相机节点控制测试；
- 距离模块测试代码；
- SDK 到 ROS2 控制接口迁移测试。

目录：

```text
SDKtest/robo-ros/
```

中存放调试后的 ROS 节点控制代码。

此外：

```text
run/usb_cam_node.py
```

作为外置 USB 摄像头节点，在最终主程序运行中也会被使用。

---

## 6. Quick Start for Users

如果已有地图文件和参数文件，普通用户推荐直接使用图形化 UI 运行项目。

进入主程序目录：

```bash
cd run
```

运行：

```bash
python3 bpi_ui_v15.py
```

UI 启动后，按照界面提示依次完成：

1. 启动底盘、雷达、摄像头和 Nav2；
2. 等待地图显示正常；
3. 进行 2D Estimate 初始位姿标定；
4. 启动 BPi 算法规划；
5. 等待覆盖路径生成；
6. 点击或发送 `G` 开始完整任务流程。

> 如果没有可用地图文件，需要先执行 SLAM 建图、地图保存和地图预处理流程，具体见 [8. SLAM Mode](#8-slam-mode)。

---

## 7. Debug Mode: Navigation

Navigation 模式用于在已有地图上进行定位、导航、路径遍历、视觉识别、抓取和投放。该模式主要面向开发者，用于调参、测试和优化。

建议按以下顺序分别在多个终端中运行。

### 7.1 Start YDLIDAR

```bash
ros2 launch ydlidar_ros2_driver x3_ydlidar_launch.py
```

### 7.2 Start RoboMaster Driver

```bash
ros2 launch robomaster_ros main.launch model:=ep conn_type:=rndis tof_0:=true tof.enabled:=true
```

### 7.3 Start Nav2

请根据实际路径修改 `map` 和 `params_file` 参数。

```bash
ros2 launch nav2_bringup bringup_launch.py \
  use_sim_time:=False \
  map:="/params&map/my_map.yaml" \
  params_file:="my_nav2_params.yaml" \
  use_composition:=False
```

如果在项目目录外运行，建议使用绝对路径，例如：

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

在 RViz 中使用 **2D Pose Estimate** 完成初始位姿标定。

### 7.5 Start External USB Camera

进入 `run/` 目录后运行：

```bash
python3 usb_cam_node.py
```

或使用绝对路径：

```bash
python3 /home/jetson/Desktop/BPi/run/usb_cam_node.py
```

### 7.6 Start Main BottlePick Node

进入 `run/` 目录后运行：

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

主程序启动后会先生成覆盖路径。路径生成完成后，在终端中按：

```text
G
```

即可开始导航、识别、抓取和分类投放任务。

---

## 8. SLAM Mode

SLAM 模式用于新场地建图。

建议按以下顺序分别在多个终端中运行。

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

如果参数文件不在当前目录，请使用绝对路径：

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

在 RViz 中观察建图效果，并通过键盘控制机器人完成场地扫描。

### 8.6 Save Map

建图完成后，运行：

```bash
ros2 run nav2_map_server map_saver_cli -f ./my_map
```

该命令会生成：

```text
my_map.pgm
my_map.yaml
```

地图保存后，可根据需要使用：

```text
params&map/tunemap_mix.py
```

对地图进行覆盖路径规划所需的预处理，生成 `my_map_fixed3.pgm` 和 `my_map_scn.yaml`。

---

## 9. Recommended Launch Order

为了避免 TF 树尚未建立、雷达数据未发布或 Nav2 未完全激活导致异常，建议按照以下顺序启动系统：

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

使用 UI 时，上述步骤已由 `run/bpi_ui_v15.py` 封装，普通用户无需手动执行全部命令。

---

## 10. Useful Commands

### Check TF connection

```bash
ros2 run tf2_ros tf2_echo map base_link
```

正常情况下应存在以下 TF 链路：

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

正常状态应为：

```text
active [3]
```

如果 AMCL 处于 inactive 状态，可手动激活：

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

如果使用 RNDIS 模式无法连接 RoboMaster，请检查：

- USB 网卡是否识别；
- RoboMaster IP 配置是否正确；
- Jetson 网络接口是否启用；
- 是否存在 IP 冲突。

如果 RNDIS 仍无法正常工作，可尝试切换 RoboMaster 的 AP 或 STA 模式。

---

### 11.2 AMCL is inactive

如果 `/initialpose` 已发布但机器人在地图中的位置没有变化，请检查：

```bash
ros2 lifecycle get /amcl
```

如果状态为：

```text
inactive [2]
```

执行：

```bash
ros2 lifecycle set /amcl activate
```

必要时等待一段时间后重复执行。

---

### 11.3 FastDDS shared memory error

如果出现 FastDDS shared memory 相关报错，可在关闭所有 ROS2 进程后执行：

```bash
rm -f /dev/shm/fastrtps_*
rm -f /dev/shm/sem.fastrtps_*
```

---

### 11.4 Clean remaining ROS processes

若程序异常退出，建议清理残留进程：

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

- 运行前请确认 RoboMaster EP、YDLIDAR X3、USB 摄像头和 WonderEcho 语音模块均已正确连接。
- 所有 Python 主程序均位于 `run/` 目录下。
- 使用命令行运行时，请注意路径中是否包含特殊字符或空格，必要时使用引号包裹路径。
- 如果更换地图，需要重新执行 SLAM 建图、地图处理和 Nav2 参数检查。
- 如果更换场地或障碍物分布，可能需要重新调整覆盖路径参数和 Nav2 costmap 参数。
- 最终展示建议使用：

```bash
cd run
python3 bpi_ui_v15.py
```

该 UI 已封装底盘驱动、雷达驱动、外置摄像头、Nav2、标定、主程序启动和任务开始流程。
