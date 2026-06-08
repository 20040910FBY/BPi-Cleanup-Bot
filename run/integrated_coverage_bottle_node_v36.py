#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
integrated_coverage_bottle_node_v34.py

ROS2 Robomaster 集成节点：
1) 生成全覆盖航点并用 Nav2 依次遍历；
2) 遍历期间双相机持续检测瓶子；
3) 覆盖航点做安全裁剪、障碍物旁稀疏过滤和投影，避免端点贴墙/贴障碍导致 Nav2 卡死；
4) 外置相机只触发“竖瓶候选集合”，并用竖直框比例过滤，避免倒地瓶被外置相机抢先触发；
5) 内置相机躺瓶加入“丢帧容忍/候选保持/短暂停车”，避免识别帧数 1、2 后被单帧丢失清零；
6) 竖瓶撞倒后的目标按“普通躺瓶”重捕获和对准处理，并保留被撞倒类别上下文，避免 SEEK→ALIGN 后丢失；
5) 检测到瓶子后取消当前 Nav2 目标，记录打断点；
6) 执行 1.py 的竖瓶撞倒 / 躺瓶对准夹取逻辑；竖瓶对准加入平滑、偏置和 ToF 中值滤波；
5) 夹住瓶子后导航到指定投放坐标，放下；
6) 返回打断点，继续之前的覆盖航点；
7) 按目标类别区分饮料瓶/易拉罐，并导航到不同投放点；
8) 识别、锁定、对准和投放阶段打印目标具体类型与分类信息；
9) 接入 I2C 语音播报模块，在确认锁定目标、抓取、分类投放、返回断点等关键阶段播报；
10) 到达饮料瓶/易拉罐收纳盒投放点后，先将机械臂抬到可调安全高度，再伸入盒口开爪投放，投放后收回，避免运输途中抬臂遮挡激光雷达。
11) 躺瓶夹取前加入更严格的最终角度/中心确认，避免瓶身还没有大致竖直就提前夹取。
12) V28：竖瓶稳定居中后，先用 ToF 分段靠近到 30cm 内，再按当前 ToF 距离执行最终撞倒；同时进一步提高闭爪撞击机械臂高度。
13) V30：到达分类投放坐标后，用 ToF 搜索/校准收纳箱位置；饮料瓶向右、易拉罐向左横移搜索，检测到箱子距离小于阈值后再前进 d-2cm 投放，投放后短退 10cm。
14) V31：投放点 ToF 二次对准增加“清空旧 ToF、等待新鲜样本、连续近距离确认、详细状态日志”，便于排查到达箱子后误横移问题。
15) V32：投放点 ToF 前进对准阶段改为 20Hz 持续发布前进速度，避免 Nav2 到点后的零速度覆盖单次 /cmd_vel 指令。
16) V33：针对新场地重做覆盖路径安全过滤：只保留主自由区域/机器人所在连通区域，增大障碍物安全边界，并逐段验证 swath 不穿越障碍物。
17) V34：默认绕过 Fields2Cover 多边形生成，改用基于安全栅格的行/列式覆盖路径，避免新地图自交轮廓触发 TopologyException/Segmentation fault。
18) V35：普通躺瓶也使用前后方向宽容夹取范围、死区、缩放和限幅，降低前后对准震荡。
19) V36：投放点 ToF 前进改为闭环前进：不再按 d-2cm 固定距离前进，而是持续前进并检测 ToF，直到距离小于可调阈值后再投放。

注意：
- 需要 Nav2 已经能接收 navigate_to_pose。
- 需要 TF 中存在 map -> base_link（或按参数 robot_base_frame 修改）。
- 饮料瓶投放点通过 dropoff_x/dropoff_y/dropoff_yaw 配置；易拉罐投放点通过 can_dropoff_x/can_dropoff_y/can_dropoff_yaw 配置。
"""

import math
import time
import sys
import select
from typing import Optional, Tuple
from collections import deque

import cv2
import yaml
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time

from cv_bridge import CvBridge
from sensor_msgs.msg import Image, Range
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Path
from nav2_msgs.action import NavigateToPose
from robomaster_msgs.action import MoveArm, GripperControl

import fields2cover as f2c
from ultralytics import YOLO

try:
    import tf2_ros
    from tf2_ros import TransformException
except Exception:  # pragma: no cover
    tf2_ros = None
    TransformException = Exception

try:
    import smbus
except Exception:  # pragma: no cover
    smbus = None


# =========================
# 语音播报模块，来自 test.py 的 I2C 协议
# =========================
I2C_ADDR = 0x34
ASR_RESULT_ADDR = 0x64
ASR_SPEAK_ADDR = 0x6E
ASR_CMDMAND = 0x00
ASR_ANNOUNCER = 0xFF


class ASRModule:
    def __init__(self, address, bus=1):
        if smbus is None:
            raise RuntimeError('smbus 未安装或不可用，无法初始化语音播报模块')
        self.bus = smbus.SMBus(bus)
        self.address = address
        self.send = [0, 0]

    def wire_write_byte(self, val):
        try:
            self.bus.write_byte(self.address, val)
            return True
        except (IOError, OSError):
            return False

    def wire_write_data_array(self, reg, val, length):
        try:
            self.bus.write_i2c_block_data(self.address, reg, val[:length])
            return True
        except (IOError, OSError):
            return False

    def wire_read_data_array(self, reg, length):
        try:
            return self.bus.read_i2c_block_data(self.address, reg, length)
        except (IOError, OSError):
            return []

    def rec_recognition(self):
        result = self.wire_read_data_array(ASR_RESULT_ADDR, 1)
        if result:
            return result
        return 0

    def speak(self, cmd, id):
        if cmd == ASR_ANNOUNCER or cmd == ASR_CMDMAND:
            self.send[0] = cmd
            self.send[1] = id
            return self.wire_write_data_array(ASR_SPEAK_ADDR, self.send, 2)
        return False


# =========================
# 基础控制器，来自 1.py
# =========================
class PID:
    def __init__(self, kp, ki, kd, setpoint=0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.setpoint = setpoint
        self.prev_error, self.integral = 0, 0
        self.last_time = time.time()

    def reset(self):
        self.prev_error, self.integral = 0, 0
        self.last_time = time.time()

    def compute(self, measurement):
        now = time.time()
        dt = max(now - self.last_time, 0.03)
        error = self.setpoint - measurement
        self.integral = max(-5, min(self.integral + error * dt, 5))
        derivative = (error - self.prev_error) / dt
        self.prev_error = error
        self.last_time = now
        return self.kp * error + self.ki * self.integral + self.kd * derivative


class PIDController:
    def __init__(self, kp, ki, kd, min_out, max_out):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.min_out, self.max_out = min_out, max_out
        self.integral, self.prev_err = 0.0, 0.0
        self.prev_time = time.time()

    def reset(self):
        self.integral, self.prev_err = 0.0, 0.0
        self.prev_time = time.time()

    def compute(self, err):
        now = time.time()
        dt = now - self.prev_time
        dt = 0.03 if (dt <= 0.0 or dt > 0.5) else dt
        p_out = self.kp * err
        self.integral += err * dt
        i_limit = self.max_out * 0.5
        if self.ki > 0:
            self.integral = max(-i_limit / self.ki, min(i_limit / self.ki, self.integral))
        i_out = self.ki * self.integral
        d_out = self.kd * ((err - self.prev_err) / dt)
        out = p_out + i_out + d_out
        self.prev_err = err
        self.prev_time = now

        if abs(err) < 1e-2:
            return 0.0
        abs_out = abs(out)
        if abs_out < self.min_out:
            out = self.min_out if out > 0 else -self.min_out
        elif abs_out > self.max_out:
            out = self.max_out if out > 0 else -self.max_out
        return out


def get_bottle_angle_and_draw(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    x1_c, y1_c = max(0, x1 - 5), max(0, y1 - 5)
    x2_c, y2_c = min(w, x2 + 5), min(h, y2 + 5)
    roi = img[y1_c:y2_c, x1_c:x2_c]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    y_coords, x_coords = np.nonzero(edges)

    if len(x_coords) < 20:
        return None

    pts = np.empty((len(x_coords), 2), dtype=np.float64)
    pts[:, 0], pts[:, 1] = x_coords, y_coords
    mean, eigenvectors, _ = cv2.PCACompute2(pts, np.empty((0)))
    dx, dy = eigenvectors[0, 0], eigenvectors[0, 1]

    center_x, center_y = int(mean[0, 0] + x1_c), int(mean[0, 1] + y1_c)
    cv2.line(
        img,
        (center_x, center_y),
        (int(center_x + dx * 60), int(center_y + dy * 60)),
        (255, 0, 255),
        3,
    )

    angle = math.degrees(math.atan2(dx, dy))
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    return -angle


def yaw_to_quat(yaw: float) -> Tuple[float, float]:
    return math.sin(yaw / 2.0), math.cos(yaw / 2.0)


# =========================
# 总任务状态
# =========================
TASK_IDLE = "IDLE"                         # 只预览，等待 G
TASK_COVERAGE_NAV = "COVERAGE_NAV"         # 正在全覆盖导航，视觉只负责发现目标
TASK_INTERRUPTING = "INTERRUPTING"         # 已发现瓶子，正在取消 Nav2 目标
TASK_SEEK_LYING = "SEEK_LYING"             # 竖瓶撞倒后，用内置相机找躺瓶
TASK_ALIGN_GRAB = "ALIGN_GRAB"             # 躺瓶对准
TASK_GRABBING = "GRABBING"                 # 机械臂夹取动作序列
TASK_ALIGN_COLLAPSE = "ALIGN_COLLAPSE"     # 竖瓶撞击前对准
TASK_COLLAPSING = "COLLAPSING"             # 撞倒动作序列
TASK_NAV_TO_DROPOFF = "NAV_TO_DROPOFF"     # 夹住后去投放点
TASK_DROPPING = "DROPPING"                 # 投放动作序列
TASK_RETURN_BREAKPOINT = "RETURN_BREAKPOINT"  # 回打断点
TASK_DONE = "DONE"

NAV_MODE_COVERAGE = "coverage"
NAV_MODE_DROPOFF = "dropoff"
NAV_MODE_RETURN = "return"


class IntegratedCoverageBottleNode(Node):
    def __init__(self):
        super().__init__('integrated_coverage_bottle_node')

        # ---------- 参数 ----------
        self.declare_parameter('map_yaml', 'my_map_scn.yaml')
        self.declare_parameter('map_pgm', 'my_map_fixed3.pgm')
        self.declare_parameter('model_collapse_path', './best.pt')
        self.declare_parameter('model_grab_path', './best_ping.pt')
        # 饮料瓶投放点：原来的投放点
        self.declare_parameter('dropoff_x', 0.0)
        self.declare_parameter('dropoff_y', 0.0)
        self.declare_parameter('dropoff_yaw', 0.0)
        # 易拉罐投放点：新增的分类投放点
        self.declare_parameter('can_dropoff_x', 7.55)
        self.declare_parameter('can_dropoff_y', -1.6)
        self.declare_parameter('can_dropoff_yaw', 0.0)
        self.declare_parameter('robot_base_frame', 'base_link')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('start_requires_g', True)
        self.declare_parameter('show_debug_image', True)
        self.declare_parameter('draw_all_grab_detections', True)
        self.declare_parameter('detection_log_interval_sec', 0.8)
        # 语音播报参数：默认使用 test.py 中的 I2C 地址和 bus=7。
        self.declare_parameter('voice_enabled', True)
        self.declare_parameter('voice_i2c_bus', 7)
        self.declare_parameter('voice_i2c_address', I2C_ADDR)
        self.declare_parameter('voice_startup_init', True)
        # test.py 中开启播报和设置音量之间用了 0.5s 延时；集成节点也必须给模块足够反应时间，
        # 否则 I2C 写入虽然返回成功，但模块可能没有真正进入播报状态。
        self.declare_parameter('voice_init_delay_sec', 0.5)
        self.declare_parameter('voice_volume_cmd', 0x07)  # 0x07 中等音量；0x06 通常为最大音量
        self.declare_parameter('voice_speech_gap_sec', 2.4)
        self.declare_parameter('voice_repeat_cooldown_sec', 6.0)
        self.declare_parameter('voice_queue_max_len', 30)
        # 启动时直接播报一次“已确定导航路线”，用于确认 integrated 节点和 I2C 模块真的打通。
        self.declare_parameter('voice_self_test_on_start', True)
        # 打印每条入队语音，方便判断是“没有触发播报”还是“I2C 写了但模块没响”。
        self.declare_parameter('voice_log_enqueue', True)
        # 发现阶段的防误检参数：只在覆盖导航/撞倒后寻找阶段使用；正式跟踪对准阶段不延迟。
        self.declare_parameter('discovery_confirm_frames', 4)
        self.declare_parameter('min_detection_conf', 0.45)
        self.declare_parameter('min_box_area_ratio', 0.001)
        self.declare_parameter('discovery_stable_px', 90.0)
        self.declare_parameter('trigger_cooldown_sec', 1.5)
        # v6：内置相机躺瓶比竖瓶更容易受地面纹理/障碍物误检影响，因此单独给躺瓶更严格的发现参数。
        # 这些只影响“覆盖导航时是否打断”和“撞倒后寻找躺瓶”，不影响已经锁定后的机械臂动作。
        self.declare_parameter('lying_discovery_confirm_frames', 2)
        self.declare_parameter('lying_min_detection_conf', 0.35)
        self.declare_parameter('lying_min_box_area_ratio', 0.0008)
        self.declare_parameter('lying_max_box_area_ratio', 0.35)
        self.declare_parameter('lying_min_elongation_ratio', 1.00)
        self.declare_parameter('lying_stable_px', 120.0)
        self.declare_parameter('lying_center_x_margin_ratio', 0.75)
        self.declare_parameter('lying_min_center_y_ratio', 0.08)
        # v11：躺瓶检测经常会隔帧丢失。不要因为丢 1~3 帧就把 1/2、2/2 的确认进度清零。
        self.declare_parameter('lying_confirm_miss_tolerance_frames', 3)
        self.declare_parameter('lying_reacquire_px', 170.0)
        self.declare_parameter('lying_class_agnostic_confirmation', True)
        # 如果某些类别只想按躺瓶处理，例如 asamu，可放入这个集合；它们会跳过一部分过严的形状过滤。
        self.declare_parameter('force_lying_classes', ['asamu','mozhua','xuebi-metal','kele-metal','tea'])
        self.declare_parameter('force_lying_min_detection_conf', 0.25)
        self.declare_parameter('force_lying_min_box_area_ratio', 0.0003)
        self.declare_parameter('force_lying_min_elongation_ratio', 1.0)
        self.declare_parameter('force_lying_center_x_margin_ratio', 0.95)
        self.declare_parameter('coverage_brake_on_lie_candidate', True)
        self.declare_parameter('lie_candidate_brake_frames', 8)
        # v8：撞倒后 SEEK_LYING 阶段已经知道前方大概率有倒瓶，必须比覆盖巡航时更容易锁定。
        self.declare_parameter('lying_seek_confirm_frames', 1)
        self.declare_parameter('lying_seek_min_detection_conf', 0.35)
        self.declare_parameter('lying_seek_min_box_area_ratio', 0.0005)
        self.declare_parameter('lying_seek_min_elongation_ratio', 1.00)
        self.declare_parameter('lying_seek_stable_px', 110.0)
        self.declare_parameter('lying_seek_center_x_margin_ratio', 0.80)
        self.declare_parameter('lying_seek_min_center_y_ratio', 0.00)
        # v12：竖瓶被撞倒后，不要用 1 帧 SEEK 直接锁死某个瞬时框；
        # 让它走和“原本就躺着的瓶子”相同的候选保持/重捕获/对准逻辑。
        # 同时把刚才被撞倒的类别临时视为 force_lying，降低被自身模型形状过滤误杀的概率。
        self.declare_parameter('post_collapse_use_normal_lie_logic', True)
        self.declare_parameter('post_collapse_force_expected_class', True)
        self.declare_parameter('post_collapse_prefer_expected_class', True)
        self.declare_parameter('post_collapse_reseek_on_align_lost', True)
        self.declare_parameter('post_collapse_reseek_max_times', 3)
        self.declare_parameter('post_collapse_reseek_delay_sec', 0.25)
        # 已经进入躺瓶对准后，跟踪可以比发现阶段稍微放松，但仍要过滤明显噪声。
        self.declare_parameter('track_min_detection_conf', 0.25)
        self.declare_parameter('track_min_box_area_ratio', 0.0005)
        self.declare_parameter('track_min_elongation_ratio', 1.00)
        self.declare_parameter('grab_tracking_allow_any_grab_class', True)
        self.declare_parameter('grab_tracking_max_dist_px', 240.0)
        # v22：最终夹取前必须让瓶身角度和中心位置都更稳定。
        # 原来 2 帧 + 角度 5/8 度迟滞过松，容易在瓶子还有明显角度时提前夹取。
        self.declare_parameter('grab_required_aligned_frames', 5)
        self.declare_parameter('grab_final_center_x_px', 10.0)
        self.declare_parameter('grab_final_center_y_px', 10.0)
        self.declare_parameter('grab_angle_lock_deg', 3.0)
        self.declare_parameter('grab_angle_unlock_deg', 6.0)
        self.declare_parameter('grab_final_angle_deg', 3.0)
        self.declare_parameter('grab_final_slow_xy_scale', 0.55)
        # v25：回退 v24 的“撞倒后把目标线下移”方案，避免小车为了把瓶子拉到画面下方而推着瓶子走。
        # 改为：保持 v23 的躺瓶对准目标线；如果被撞倒的瓶子在画面中间偏上，
        # 不再让底盘继续向前顶瓶子，而是在夹取动作里适当增加机械臂前伸距离。
        self.declare_parameter('grab_arm_x', 0.21)
        self.declare_parameter('post_collapse_dynamic_grab_x', True)
        self.declare_parameter('post_collapse_grab_arm_x_near', 0.21)
        self.declare_parameter('post_collapse_grab_arm_x_far', 0.235)
        self.declare_parameter('post_collapse_far_y_threshold_px', 12.0)
        self.declare_parameter('post_collapse_too_far_y_px', 75.0)
        self.declare_parameter('post_collapse_block_forward_when_upper', True)
        # v29：撞倒后的瓶子进入夹取对准后，前后方向不要再用强 PID 反复顶瓶子。
        # 当左右和角度已经基本到位时，允许较宽的前后误差范围直接夹取；
        # 不满足时也对前后速度做死区、缩放和限幅，降低底盘前后振荡。
        self.declare_parameter('post_collapse_y_upper_accept_px', 70.0)
        self.declare_parameter('post_collapse_y_lower_accept_px', 28.0)
        self.declare_parameter('post_collapse_freeze_vx_when_ready', True)
        self.declare_parameter('post_collapse_vx_deadband_px', 25.0)
        self.declare_parameter('post_collapse_vx_scale', 0.25)
        self.declare_parameter('post_collapse_vx_max', 0.025)
        self.declare_parameter('post_collapse_allow_grab_when_angle_locked', True)
        self.declare_parameter('grab_aligned_miss_tolerance_frames', 6)
        self.declare_parameter('grab_max_align_sec', 18.0)
        self.declare_parameter('grab_rotate_only_when_near_center', True)
        self.declare_parameter('grab_rotation_xy_gate_px', 65.0)
        self.declare_parameter('grab_z_min_out', 0.8)
        self.declare_parameter('grab_z_max_out', 12.0)
        self.declare_parameter('tracking_lost_patience_frames', 55)
        self.declare_parameter('failure_cooldown_sec', 6.0)
        # 覆盖路径安全参数：Fields2Cover 生成的 swath 端点常常贴在边界上，
        # 直接作为 Nav2 goal 容易落在膨胀层/墙边，导致局部规划器卡死。
        self.declare_parameter('coverage_robot_width', 0.40)
        # V33：新场地障碍物更近、地图边缘噪声更多，因此默认更保守。
        # op_width 稍微收窄保证覆盖；腐蚀/clearance/keepout 增大，防止 swath 穿过障碍物或贴边。
        self.declare_parameter('coverage_op_width', 0.30)
        self.declare_parameter('coverage_endpoint_trim_m', 0.35)
        self.declare_parameter('coverage_min_swath_length_m', 1.20)
        self.declare_parameter('coverage_min_clearance_m', 0.40)
        self.declare_parameter('coverage_cell_erosion_m', 0.38)
        self.declare_parameter('coverage_safe_projection_radius_m', 1.00)
        self.declare_parameter('coverage_use_safe_goal_projection', True)
        self.declare_parameter('coverage_skip_unsafe_waypoints', True)
        # V33：只在主自由区域里生成覆盖线，避免新地图外部白色空区域/噪声被 Fields2Cover 当作可覆盖区域。
        # 优先选择机器人当前所在连通区域；如果 TF 不可用，则选择不接触地图边界的最大连通区域。
        self.declare_parameter('coverage_select_main_component', True)
        self.declare_parameter('coverage_prefer_robot_component', True)
        self.declare_parameter('coverage_reject_border_touching_components', True)
        self.declare_parameter('coverage_min_component_area_m2', 1.00)
        self.declare_parameter('coverage_component_robot_fallback_to_nearest', True)
        # V33：生成后逐条验证覆盖线，线段任意采样点离障碍物太近就丢弃，防止轨迹直接穿过障碍物。
        self.declare_parameter('coverage_validate_swath_clearance', True)
        self.declare_parameter('coverage_swath_min_clearance_m', 0.38)
        # V34：默认使用安全栅格覆盖规划器，不再把复杂/自交轮廓交给 Fields2Cover，避免 TopologyException/段错误。
        # 可选值：'auto' 自动在水平/垂直扫描中选择更顺的方向；'row' 水平扫描；'col' 垂直扫描。
        self.declare_parameter('coverage_use_grid_planner', True)
        self.declare_parameter('coverage_grid_axis', 'col')
        self.declare_parameter('coverage_grid_min_segment_m', 0.60)
        # v4/V33：减少内部障碍物周围的碎片航线。
        # 思路：把内部障碍物额外扩大一圈，并跳过贴近内部障碍物的短 swath 片段，
        # 避免 Nav2 在障碍物边上反复绕圈。
        self.declare_parameter('coverage_inner_obstacle_keepout_m', 0.75)
        self.declare_parameter('coverage_skip_near_obstacle_fragments', True)
        self.declare_parameter('coverage_near_obstacle_min_clearance_m', 0.80)
        self.declare_parameter('coverage_near_obstacle_max_swath_length_m', 3.50)
        self.declare_parameter('coverage_swath_sample_step_m', 0.05)
        # v5：相机职责分离参数。
        # 内置相机：负责识别“可夹取的倒地瓶/金属罐”等完整集合。
        # 外置相机：只负责识别需要先撞倒的“竖瓶”子集合，并额外要求检测框偏竖直，
        # 防止倒地瓶或可直接夹取目标被外置相机抢先打断覆盖导航。
        self.declare_parameter('grab_classes', [
            'asamu', 'kele-bottle', 'kele-metal', 'kuang',
            'mozhua', 'tea', 'xuebi-bottle', 'xuebi-metal'
        ])
        # 分类集合：抓取完成后根据类别决定投放点
        self.declare_parameter('bottle_classes', [
            'asamu', 'kele-bottle', 'kuang', 'tea', 'xuebi-bottle'
        ])
        self.declare_parameter('can_classes', [
            'kele-metal', 'mozhua', 'xuebi-metal'
        ])
        self.declare_parameter('vertical_classes', [
            'kele-bottle', 'kuang',  'xuebi-bottle'
        ])
        self.declare_parameter('tall_group', [
            'kele-bottle', 'kuang',  'xuebi-bottle'
        ])
        self.declare_parameter('vertical_min_aspect_ratio', 1.25)
        self.declare_parameter('vertical_max_area_ratio', 0.70)
        self.declare_parameter('enforce_vertical_classes_subset', True)
        # v9：竖瓶对准和撞击重新调度。
        # 1) 对准不再只用瞬时 bbox 中心，而是用平滑中心 + 可调 aim_x 偏置；
        # 2) ToF 不再用单次读数，而是用最近若干帧中值，降低有时短、有时过冲的问题；
        # 3) 取消 v8 过大的固定最小冲撞距离，改为 ToF 距离 + 推过瓶子的补偿，并加上下限/上限。
        self.declare_parameter('collapse_aim_x_offset_px', 0.0)
        self.declare_parameter('collapse_deadzone_x_px', 10.0)
        self.declare_parameter('collapse_required_aligned_frames', 10)
        self.declare_parameter('collapse_yaw_max_cmd', 18.0)
        self.declare_parameter('collapse_smooth_alpha', 0.35)
        self.declare_parameter('collapse_align_timeout_sec', 12.0)
        self.declare_parameter('collapse_tracking_max_dist_px', 180.0)
        self.declare_parameter('collapse_settle_before_impact_sec', 0.50)
        self.declare_parameter('tof_filter_window', 7)
        self.declare_parameter('tof_valid_min_mm', 5.0)
        self.declare_parameter('tof_valid_max_mm', 1800.0)
        self.declare_parameter('tof_default_mm', 300.0)
        self.declare_parameter('collapse_impact_speed', 0.24)
        self.declare_parameter('collapse_extra_distance_mm', 360.0)  # fixed 距离关闭时使用
        self.declare_parameter('collapse_min_distance_m', 0.55)
        self.declare_parameter('collapse_max_distance_m', 0.95)
        self.declare_parameter('collapse_min_travel_time', 0.35)
        self.declare_parameter('collapse_max_travel_time', 4.20)
        # v28：竖瓶稳定居中后，先用 ToF 分段靠近到 30cm 内，
        # 再按“当前 ToF 距离”执行最终撞倒，避免固定距离导致有时撞多、有时撞少。
        # 若需要回退旧逻辑，可把 collapse_tof_staged_approach_enabled 设为 false。
        self.declare_parameter('collapse_tof_staged_approach_enabled', True)
        self.declare_parameter('collapse_approach_threshold_mm', 300.0)
        self.declare_parameter('collapse_approach_step_m', 0.05)
        self.declare_parameter('collapse_approach_speed', 0.12)
        self.declare_parameter('collapse_approach_step_wait_sec', 0.18)
        self.declare_parameter('collapse_approach_max_steps', 12)
        self.declare_parameter('collapse_final_min_distance_m', 0.06)
        self.declare_parameter('collapse_final_max_distance_m', 0.34)
        # 兼容旧逻辑的参数：当 collapse_tof_staged_approach_enabled=false 时仍可使用。
        self.declare_parameter('collapse_use_fixed_impact_distance', True)
        self.declare_parameter('collapse_fixed_impact_distance_m', 0.78)
        self.declare_parameter('collapse_tof_distance_gain', 0.65)
        # v28：竖瓶撞击姿态参数。撞击前再次闭合爪子，并把机械臂升得更高，
        # 让“竖直向下的闭合爪”成为主要撞击接触点，而不是相机/机身前部擦到瓶子。
        self.declare_parameter('collapse_close_gripper_before_impact', True)
        self.declare_parameter('collapse_gripper_power', 0.8)
        self.declare_parameter('collapse_arm_x', 0.16)
        self.declare_parameter('collapse_arm_z_tall', 0.130)
        self.declare_parameter('collapse_arm_z_short', 0.120)
        self.declare_parameter('collapse_arm_lower_wait_sec', 1.0)
        self.declare_parameter('collapse_restore_arm_x', 0.16)
        self.declare_parameter('collapse_restore_arm_z', 0.10)
        self.declare_parameter('collapse_restore_wait_sec', 1.1)
        # 收纳盒投放参数。当前方案：夹取后立即抬到收纳盒投放高度进行运输，
        # 到达投放点后直接伸入收纳盒并开爪投放；投放后再收回低风险姿态。
        self.declare_parameter('bin_drop_enabled', True)
        self.declare_parameter('bin_drop_arm_lift_x', 0.16)
        self.declare_parameter('bin_drop_arm_extend_x', 0.21)
        self.declare_parameter('bottle_bin_drop_arm_z', 0.14)
        self.declare_parameter('can_bin_drop_arm_z', 0.14)
        self.declare_parameter('bin_drop_arm_retract_x', 0.16)
        self.declare_parameter('bin_drop_arm_retract_z', 0.10)
        self.declare_parameter('bin_drop_lift_wait_sec', 1.0)
        self.declare_parameter('bin_drop_extend_wait_sec', 1.2)
        self.declare_parameter('bin_drop_open_wait_sec', 1.0)
        self.declare_parameter('bin_drop_retract_wait_sec', 1.0)
        # 投放后短距离后退，避免返回断点前贴近收纳箱。
        # v26 修改：开爪投放后不再先回到低位原始姿态再后退，
        # 而是先把机械臂收回/抬高到安全后退姿态，完成后退后再降回低风险运输姿态，
        # 避免机械爪在后退时勾住收纳箱边缘。
        self.declare_parameter('dropoff_backoff_arm_x', 0.16)
        self.declare_parameter('dropoff_backoff_arm_z', 0.16)
        self.declare_parameter('dropoff_backoff_arm_wait_sec', 0.9)
        self.declare_parameter('dropoff_lower_after_backoff', True)
        self.declare_parameter('dropoff_lower_after_backoff_wait_sec', 0.9)
        self.declare_parameter('dropoff_backoff_enabled', True)
        # v30：投放完成后只需要先短退 10cm，避免继续贴着/碰到收纳箱。
        self.declare_parameter('dropoff_backoff_distance_m', 0.10)
        self.declare_parameter('dropoff_backoff_speed', 0.18)
        self.declare_parameter('dropoff_backoff_min_time_sec', 0.45)
        self.declare_parameter('dropoff_backoff_max_time_sec', 1.5)
        # v30：到达 Nav2 投放坐标后，用前向 ToF 二次对准收纳箱。
        # 若 ToF 距离仍大于阈值，认为正前方没有对准箱子：饮料瓶向右横移，易拉罐向左横移，
        # 每次横移固定距离后重新读取 ToF；当距离小于阈值时，前进 d-2cm 再投放。
        # ROS/Robomaster 常用坐标下 linear.y > 0 为左移，所以默认：饮料瓶右移=-1，易拉罐左移=+1。
        self.declare_parameter('dropoff_tof_align_enabled', True)
        self.declare_parameter('dropoff_tof_threshold_mm', 400.0)
        self.declare_parameter('dropoff_tof_side_step_m', 0.10)
        self.declare_parameter('dropoff_tof_side_speed', 0.12)
        self.declare_parameter('dropoff_tof_side_wait_sec', 0.25)
        self.declare_parameter('dropoff_tof_initial_wait_sec', 0.35)
        self.declare_parameter('dropoff_tof_max_steps', 8)
        self.declare_parameter('dropoff_tof_bottle_side_direction', -1.0)
        self.declare_parameter('dropoff_tof_can_side_direction', 1.0)
        self.declare_parameter('dropoff_tof_forward_margin_m', 0.02)
        self.declare_parameter('dropoff_tof_forward_speed', 0.18)
        self.declare_parameter('dropoff_tof_forward_min_m', 0.0)
        self.declare_parameter('dropoff_tof_forward_max_m', 0.18)
        self.declare_parameter('dropoff_tof_forward_min_time_sec', 0.15)
        self.declare_parameter('dropoff_tof_forward_max_time_sec', 3.0)
        # V36：投放点前进改为 ToF 闭环，低速前进到距离小于该阈值再投放。默认 10mm=1cm。
        self.declare_parameter('dropoff_tof_forward_stop_mm', 20.0)
        # v31：投放点 ToF 调试与防误动参数。
        # V30 直接使用共享 ToF history 的中值，可能读到撞瓶/导航阶段残留的旧距离，导致明明到箱子前也横移。
        # V31 在开始投放点二次对准时清空历史，并要求新鲜 ToF 样本；同时打印每次读取和运动状态。
        self.declare_parameter('dropoff_tof_debug_enabled', True)
        self.declare_parameter('dropoff_tof_clear_history_on_start', True)
        self.declare_parameter('dropoff_tof_min_fresh_samples', 2)
        self.declare_parameter('dropoff_tof_max_sample_age_sec', 0.80)
        self.declare_parameter('dropoff_tof_no_fresh_max_wait_sec', 4.0)
        self.declare_parameter('dropoff_tof_near_confirm_reads', 2)

        self.map_yaml = self.get_parameter('map_yaml').get_parameter_value().string_value
        self.map_pgm = self.get_parameter('map_pgm').get_parameter_value().string_value
        self.dropoff_x = self.get_parameter('dropoff_x').get_parameter_value().double_value
        self.dropoff_y = self.get_parameter('dropoff_y').get_parameter_value().double_value
        self.dropoff_yaw = self.get_parameter('dropoff_yaw').get_parameter_value().double_value
        self.can_dropoff_x = self.get_parameter('can_dropoff_x').get_parameter_value().double_value
        self.can_dropoff_y = self.get_parameter('can_dropoff_y').get_parameter_value().double_value
        self.can_dropoff_yaw = self.get_parameter('can_dropoff_yaw').get_parameter_value().double_value
        self.robot_base_frame = self.get_parameter('robot_base_frame').get_parameter_value().string_value
        self.map_frame = self.get_parameter('map_frame').get_parameter_value().string_value
        self.start_requires_g = self.get_parameter('start_requires_g').get_parameter_value().bool_value
        self.show_debug_image = self.get_parameter('show_debug_image').get_parameter_value().bool_value
        self.draw_all_grab_detections = self.get_parameter('draw_all_grab_detections').get_parameter_value().bool_value
        self.detection_log_interval_sec = max(0.0, self.get_parameter('detection_log_interval_sec').get_parameter_value().double_value)
        self.voice_enabled = self.get_parameter('voice_enabled').get_parameter_value().bool_value
        self.voice_i2c_bus = self.get_parameter('voice_i2c_bus').get_parameter_value().integer_value
        self.voice_i2c_address = self.get_parameter('voice_i2c_address').get_parameter_value().integer_value
        self.voice_startup_init = self.get_parameter('voice_startup_init').get_parameter_value().bool_value
        self.voice_init_delay_sec = max(0.0, self.get_parameter('voice_init_delay_sec').get_parameter_value().double_value)
        self.voice_volume_cmd = self.get_parameter('voice_volume_cmd').get_parameter_value().integer_value
        self.voice_speech_gap_sec = max(0.1, self.get_parameter('voice_speech_gap_sec').get_parameter_value().double_value)
        self.voice_repeat_cooldown_sec = max(0.0, self.get_parameter('voice_repeat_cooldown_sec').get_parameter_value().double_value)
        self.voice_queue_max_len = max(1, self.get_parameter('voice_queue_max_len').get_parameter_value().integer_value)
        self.voice_self_test_on_start = self.get_parameter('voice_self_test_on_start').get_parameter_value().bool_value
        self.voice_log_enqueue = self.get_parameter('voice_log_enqueue').get_parameter_value().bool_value
        self.discovery_confirm_frames = max(1, self.get_parameter('discovery_confirm_frames').get_parameter_value().integer_value)
        self.min_detection_conf = self.get_parameter('min_detection_conf').get_parameter_value().double_value
        self.min_box_area_ratio = self.get_parameter('min_box_area_ratio').get_parameter_value().double_value
        self.discovery_stable_px = self.get_parameter('discovery_stable_px').get_parameter_value().double_value
        self.trigger_cooldown_sec = self.get_parameter('trigger_cooldown_sec').get_parameter_value().double_value
        self.lying_discovery_confirm_frames = max(1, self.get_parameter('lying_discovery_confirm_frames').get_parameter_value().integer_value)
        self.lying_min_detection_conf = self.get_parameter('lying_min_detection_conf').get_parameter_value().double_value
        self.lying_min_box_area_ratio = max(0.0, self.get_parameter('lying_min_box_area_ratio').get_parameter_value().double_value)
        self.lying_max_box_area_ratio = max(0.0, self.get_parameter('lying_max_box_area_ratio').get_parameter_value().double_value)
        self.lying_min_elongation_ratio = max(1.0, self.get_parameter('lying_min_elongation_ratio').get_parameter_value().double_value)
        self.lying_stable_px = self.get_parameter('lying_stable_px').get_parameter_value().double_value
        self.lying_center_x_margin_ratio = max(0.0, min(1.0, self.get_parameter('lying_center_x_margin_ratio').get_parameter_value().double_value))
        self.lying_min_center_y_ratio = max(0.0, min(1.0, self.get_parameter('lying_min_center_y_ratio').get_parameter_value().double_value))
        self.lying_confirm_miss_tolerance_frames = max(0, self.get_parameter('lying_confirm_miss_tolerance_frames').get_parameter_value().integer_value)
        self.lying_reacquire_px = max(self.lying_stable_px, self.get_parameter('lying_reacquire_px').get_parameter_value().double_value)
        self.lying_class_agnostic_confirmation = self.get_parameter('lying_class_agnostic_confirmation').get_parameter_value().bool_value
        self.FORCE_LYING_CLASSES = self.get_string_set_param('force_lying_classes')
        self.force_lying_min_detection_conf = self.get_parameter('force_lying_min_detection_conf').get_parameter_value().double_value
        self.force_lying_min_box_area_ratio = max(0.0, self.get_parameter('force_lying_min_box_area_ratio').get_parameter_value().double_value)
        self.force_lying_min_elongation_ratio = max(1.0, self.get_parameter('force_lying_min_elongation_ratio').get_parameter_value().double_value)
        self.force_lying_center_x_margin_ratio = max(0.0, min(1.0, self.get_parameter('force_lying_center_x_margin_ratio').get_parameter_value().double_value))
        self.coverage_brake_on_lie_candidate = self.get_parameter('coverage_brake_on_lie_candidate').get_parameter_value().bool_value
        self.lie_candidate_brake_frames = max(0, self.get_parameter('lie_candidate_brake_frames').get_parameter_value().integer_value)
        self.lying_seek_confirm_frames = max(1, self.get_parameter('lying_seek_confirm_frames').get_parameter_value().integer_value)
        self.lying_seek_min_detection_conf = self.get_parameter('lying_seek_min_detection_conf').get_parameter_value().double_value
        self.lying_seek_min_box_area_ratio = max(0.0, self.get_parameter('lying_seek_min_box_area_ratio').get_parameter_value().double_value)
        self.lying_seek_min_elongation_ratio = max(1.0, self.get_parameter('lying_seek_min_elongation_ratio').get_parameter_value().double_value)
        self.lying_seek_stable_px = self.get_parameter('lying_seek_stable_px').get_parameter_value().double_value
        self.lying_seek_center_x_margin_ratio = max(0.0, min(1.0, self.get_parameter('lying_seek_center_x_margin_ratio').get_parameter_value().double_value))
        self.lying_seek_min_center_y_ratio = max(0.0, min(1.0, self.get_parameter('lying_seek_min_center_y_ratio').get_parameter_value().double_value))
        self.post_collapse_use_normal_lie_logic = self.get_parameter('post_collapse_use_normal_lie_logic').get_parameter_value().bool_value
        self.post_collapse_force_expected_class = self.get_parameter('post_collapse_force_expected_class').get_parameter_value().bool_value
        self.post_collapse_prefer_expected_class = self.get_parameter('post_collapse_prefer_expected_class').get_parameter_value().bool_value
        self.post_collapse_reseek_on_align_lost = self.get_parameter('post_collapse_reseek_on_align_lost').get_parameter_value().bool_value
        self.post_collapse_reseek_max_times = max(0, self.get_parameter('post_collapse_reseek_max_times').get_parameter_value().integer_value)
        self.post_collapse_reseek_delay_sec = max(0.0, self.get_parameter('post_collapse_reseek_delay_sec').get_parameter_value().double_value)
        self.track_min_detection_conf = self.get_parameter('track_min_detection_conf').get_parameter_value().double_value
        self.track_min_box_area_ratio = max(0.0, self.get_parameter('track_min_box_area_ratio').get_parameter_value().double_value)
        self.track_min_elongation_ratio = max(1.0, self.get_parameter('track_min_elongation_ratio').get_parameter_value().double_value)
        self.grab_tracking_allow_any_grab_class = self.get_parameter('grab_tracking_allow_any_grab_class').get_parameter_value().bool_value
        self.grab_tracking_max_dist_px = max(20.0, self.get_parameter('grab_tracking_max_dist_px').get_parameter_value().double_value)
        self.grab_required_aligned_frames = max(1, self.get_parameter('grab_required_aligned_frames').get_parameter_value().integer_value)
        self.grab_final_center_x_px = max(1.0, self.get_parameter('grab_final_center_x_px').get_parameter_value().double_value)
        self.grab_final_center_y_px = max(1.0, self.get_parameter('grab_final_center_y_px').get_parameter_value().double_value)
        self.grab_angle_lock_deg = max(0.5, self.get_parameter('grab_angle_lock_deg').get_parameter_value().double_value)
        self.grab_angle_unlock_deg = max(self.grab_angle_lock_deg, self.get_parameter('grab_angle_unlock_deg').get_parameter_value().double_value)
        self.grab_final_angle_deg = max(0.5, self.get_parameter('grab_final_angle_deg').get_parameter_value().double_value)
        self.grab_final_slow_xy_scale = max(0.0, min(1.0, self.get_parameter('grab_final_slow_xy_scale').get_parameter_value().double_value))
        self.grab_arm_x = self.get_parameter('grab_arm_x').get_parameter_value().double_value
        self.post_collapse_dynamic_grab_x = self.get_parameter('post_collapse_dynamic_grab_x').get_parameter_value().bool_value
        self.post_collapse_grab_arm_x_near = self.get_parameter('post_collapse_grab_arm_x_near').get_parameter_value().double_value
        self.post_collapse_grab_arm_x_far = self.get_parameter('post_collapse_grab_arm_x_far').get_parameter_value().double_value
        self.post_collapse_far_y_threshold_px = max(0.0, self.get_parameter('post_collapse_far_y_threshold_px').get_parameter_value().double_value)
        self.post_collapse_too_far_y_px = max(self.post_collapse_far_y_threshold_px, self.get_parameter('post_collapse_too_far_y_px').get_parameter_value().double_value)
        self.post_collapse_block_forward_when_upper = self.get_parameter('post_collapse_block_forward_when_upper').get_parameter_value().bool_value
        self.post_collapse_y_upper_accept_px = max(0.0, self.get_parameter('post_collapse_y_upper_accept_px').get_parameter_value().double_value)
        self.post_collapse_y_lower_accept_px = max(0.0, self.get_parameter('post_collapse_y_lower_accept_px').get_parameter_value().double_value)
        self.post_collapse_freeze_vx_when_ready = self.get_parameter('post_collapse_freeze_vx_when_ready').get_parameter_value().bool_value
        self.post_collapse_vx_deadband_px = max(0.0, self.get_parameter('post_collapse_vx_deadband_px').get_parameter_value().double_value)
        self.post_collapse_vx_scale = max(0.0, min(1.0, self.get_parameter('post_collapse_vx_scale').get_parameter_value().double_value))
        self.post_collapse_vx_max = max(0.0, self.get_parameter('post_collapse_vx_max').get_parameter_value().double_value)
        self.post_collapse_allow_grab_when_angle_locked = self.get_parameter('post_collapse_allow_grab_when_angle_locked').get_parameter_value().bool_value
        self.grab_aligned_miss_tolerance_frames = max(0, self.get_parameter('grab_aligned_miss_tolerance_frames').get_parameter_value().integer_value)
        self.grab_max_align_sec = max(1.0, self.get_parameter('grab_max_align_sec').get_parameter_value().double_value)
        self.grab_rotate_only_when_near_center = self.get_parameter('grab_rotate_only_when_near_center').get_parameter_value().bool_value
        self.grab_rotation_xy_gate_px = max(0.0, self.get_parameter('grab_rotation_xy_gate_px').get_parameter_value().double_value)
        self.grab_z_min_out = max(0.0, self.get_parameter('grab_z_min_out').get_parameter_value().double_value)
        self.grab_z_max_out = max(self.grab_z_min_out, self.get_parameter('grab_z_max_out').get_parameter_value().double_value)
        self.tracking_lost_patience_frames = max(1, self.get_parameter('tracking_lost_patience_frames').get_parameter_value().integer_value)
        self.failure_cooldown_sec = max(self.trigger_cooldown_sec, self.get_parameter('failure_cooldown_sec').get_parameter_value().double_value)
        self.coverage_robot_width = self.get_parameter('coverage_robot_width').get_parameter_value().double_value
        self.coverage_op_width = self.get_parameter('coverage_op_width').get_parameter_value().double_value
        self.coverage_endpoint_trim_m = max(0.0, self.get_parameter('coverage_endpoint_trim_m').get_parameter_value().double_value)
        self.coverage_min_swath_length_m = max(0.0, self.get_parameter('coverage_min_swath_length_m').get_parameter_value().double_value)
        self.coverage_min_clearance_m = max(0.0, self.get_parameter('coverage_min_clearance_m').get_parameter_value().double_value)
        self.coverage_cell_erosion_m = max(0.0, self.get_parameter('coverage_cell_erosion_m').get_parameter_value().double_value)
        self.coverage_safe_projection_radius_m = max(0.0, self.get_parameter('coverage_safe_projection_radius_m').get_parameter_value().double_value)
        self.coverage_use_safe_goal_projection = self.get_parameter('coverage_use_safe_goal_projection').get_parameter_value().bool_value
        self.coverage_skip_unsafe_waypoints = self.get_parameter('coverage_skip_unsafe_waypoints').get_parameter_value().bool_value
        self.coverage_select_main_component = self.get_parameter('coverage_select_main_component').get_parameter_value().bool_value
        self.coverage_prefer_robot_component = self.get_parameter('coverage_prefer_robot_component').get_parameter_value().bool_value
        self.coverage_reject_border_touching_components = self.get_parameter('coverage_reject_border_touching_components').get_parameter_value().bool_value
        self.coverage_min_component_area_m2 = max(0.0, self.get_parameter('coverage_min_component_area_m2').get_parameter_value().double_value)
        self.coverage_component_robot_fallback_to_nearest = self.get_parameter('coverage_component_robot_fallback_to_nearest').get_parameter_value().bool_value
        self.coverage_validate_swath_clearance = self.get_parameter('coverage_validate_swath_clearance').get_parameter_value().bool_value
        self.coverage_swath_min_clearance_m = max(0.0, self.get_parameter('coverage_swath_min_clearance_m').get_parameter_value().double_value)
        self.coverage_use_grid_planner = self.get_parameter('coverage_use_grid_planner').get_parameter_value().bool_value
        self.coverage_grid_axis = self.get_parameter('coverage_grid_axis').get_parameter_value().string_value.strip().lower()
        if self.coverage_grid_axis not in ('auto', 'row', 'col'):
            self.get_logger().warn(f"coverage_grid_axis={self.coverage_grid_axis!r} 无效，已改为 auto")
            self.coverage_grid_axis = 'auto'
        self.coverage_grid_min_segment_m = max(0.05, self.get_parameter('coverage_grid_min_segment_m').get_parameter_value().double_value)
        self.coverage_inner_obstacle_keepout_m = max(0.0, self.get_parameter('coverage_inner_obstacle_keepout_m').get_parameter_value().double_value)
        self.coverage_skip_near_obstacle_fragments = self.get_parameter('coverage_skip_near_obstacle_fragments').get_parameter_value().bool_value
        self.coverage_near_obstacle_min_clearance_m = max(0.0, self.get_parameter('coverage_near_obstacle_min_clearance_m').get_parameter_value().double_value)
        self.coverage_near_obstacle_max_swath_length_m = max(0.0, self.get_parameter('coverage_near_obstacle_max_swath_length_m').get_parameter_value().double_value)
        self.coverage_swath_sample_step_m = max(0.02, self.get_parameter('coverage_swath_sample_step_m').get_parameter_value().double_value)
        self.GRAB_CLASSES = self.get_string_set_param('grab_classes')
        self.VERTICAL_CLASSES = self.get_string_set_param('vertical_classes')
        self.TALL_GROUP = self.get_string_set_param('tall_group')
        self.BOTTLE_CLASSES = self.get_string_set_param('bottle_classes')
        self.CAN_CLASSES = self.get_string_set_param('can_classes')
        self.vertical_min_aspect_ratio = max(0.0, self.get_parameter('vertical_min_aspect_ratio').get_parameter_value().double_value)
        self.vertical_max_area_ratio = max(0.0, self.get_parameter('vertical_max_area_ratio').get_parameter_value().double_value)
        self.enforce_vertical_classes_subset = self.get_parameter('enforce_vertical_classes_subset').get_parameter_value().bool_value
        self.collapse_aim_x_offset_px = self.get_parameter('collapse_aim_x_offset_px').get_parameter_value().double_value
        self.DEADZONE_X_COLLAPSE = max(2.0, self.get_parameter('collapse_deadzone_x_px').get_parameter_value().double_value)
        self.collapse_required_aligned_frames = max(1, self.get_parameter('collapse_required_aligned_frames').get_parameter_value().integer_value)
        self.collapse_yaw_max_cmd = max(1.0, self.get_parameter('collapse_yaw_max_cmd').get_parameter_value().double_value)
        self.collapse_smooth_alpha = max(0.05, min(1.0, self.get_parameter('collapse_smooth_alpha').get_parameter_value().double_value))
        self.collapse_align_timeout_sec = max(2.0, self.get_parameter('collapse_align_timeout_sec').get_parameter_value().double_value)
        self.collapse_tracking_max_dist_px = max(20.0, self.get_parameter('collapse_tracking_max_dist_px').get_parameter_value().double_value)
        self.collapse_settle_before_impact_sec = max(0.01, self.get_parameter('collapse_settle_before_impact_sec').get_parameter_value().double_value)
        self.tof_filter_window = max(1, self.get_parameter('tof_filter_window').get_parameter_value().integer_value)
        self.tof_valid_min_mm = max(0.0, self.get_parameter('tof_valid_min_mm').get_parameter_value().double_value)
        self.tof_valid_max_mm = max(self.tof_valid_min_mm + 1.0, self.get_parameter('tof_valid_max_mm').get_parameter_value().double_value)
        self.tof_default_mm = max(self.tof_valid_min_mm, self.get_parameter('tof_default_mm').get_parameter_value().double_value)
        self.collapse_impact_speed = max(0.05, self.get_parameter('collapse_impact_speed').get_parameter_value().double_value)
        self.collapse_extra_distance_mm = self.get_parameter('collapse_extra_distance_mm').get_parameter_value().double_value
        self.collapse_min_distance_m = max(0.0, self.get_parameter('collapse_min_distance_m').get_parameter_value().double_value)
        self.collapse_max_distance_m = max(self.collapse_min_distance_m, self.get_parameter('collapse_max_distance_m').get_parameter_value().double_value)
        self.collapse_min_travel_time = max(0.0, self.get_parameter('collapse_min_travel_time').get_parameter_value().double_value)
        self.collapse_max_travel_time = max(self.collapse_min_travel_time, self.get_parameter('collapse_max_travel_time').get_parameter_value().double_value)
        self.collapse_tof_staged_approach_enabled = self.get_parameter('collapse_tof_staged_approach_enabled').get_parameter_value().bool_value
        self.collapse_approach_threshold_mm = max(50.0, self.get_parameter('collapse_approach_threshold_mm').get_parameter_value().double_value)
        self.collapse_approach_step_m = max(0.01, self.get_parameter('collapse_approach_step_m').get_parameter_value().double_value)
        self.collapse_approach_speed = max(0.03, self.get_parameter('collapse_approach_speed').get_parameter_value().double_value)
        self.collapse_approach_step_wait_sec = max(0.05, self.get_parameter('collapse_approach_step_wait_sec').get_parameter_value().double_value)
        self.collapse_approach_max_steps = max(1, self.get_parameter('collapse_approach_max_steps').get_parameter_value().integer_value)
        self.collapse_final_min_distance_m = max(0.01, self.get_parameter('collapse_final_min_distance_m').get_parameter_value().double_value)
        self.collapse_final_max_distance_m = max(self.collapse_final_min_distance_m, self.get_parameter('collapse_final_max_distance_m').get_parameter_value().double_value)
        self.collapse_use_fixed_impact_distance = self.get_parameter('collapse_use_fixed_impact_distance').get_parameter_value().bool_value
        self.collapse_fixed_impact_distance_m = max(0.05, self.get_parameter('collapse_fixed_impact_distance_m').get_parameter_value().double_value)
        self.collapse_tof_distance_gain = max(0.0, self.get_parameter('collapse_tof_distance_gain').get_parameter_value().double_value)
        self.collapse_close_gripper_before_impact = self.get_parameter('collapse_close_gripper_before_impact').get_parameter_value().bool_value
        self.collapse_gripper_power = self.get_parameter('collapse_gripper_power').get_parameter_value().double_value
        self.collapse_arm_x = self.get_parameter('collapse_arm_x').get_parameter_value().double_value
        self.collapse_arm_z_tall = self.get_parameter('collapse_arm_z_tall').get_parameter_value().double_value
        self.collapse_arm_z_short = self.get_parameter('collapse_arm_z_short').get_parameter_value().double_value
        self.collapse_arm_lower_wait_sec = max(0.1, self.get_parameter('collapse_arm_lower_wait_sec').get_parameter_value().double_value)
        self.collapse_restore_arm_x = self.get_parameter('collapse_restore_arm_x').get_parameter_value().double_value
        self.collapse_restore_arm_z = self.get_parameter('collapse_restore_arm_z').get_parameter_value().double_value
        self.collapse_restore_wait_sec = max(0.1, self.get_parameter('collapse_restore_wait_sec').get_parameter_value().double_value)
        self.bin_drop_enabled = self.get_parameter('bin_drop_enabled').get_parameter_value().bool_value
        self.bin_drop_arm_lift_x = self.get_parameter('bin_drop_arm_lift_x').get_parameter_value().double_value
        self.bin_drop_arm_extend_x = self.get_parameter('bin_drop_arm_extend_x').get_parameter_value().double_value
        self.bottle_bin_drop_arm_z = self.get_parameter('bottle_bin_drop_arm_z').get_parameter_value().double_value
        self.can_bin_drop_arm_z = self.get_parameter('can_bin_drop_arm_z').get_parameter_value().double_value
        self.bin_drop_arm_retract_x = self.get_parameter('bin_drop_arm_retract_x').get_parameter_value().double_value
        self.bin_drop_arm_retract_z = self.get_parameter('bin_drop_arm_retract_z').get_parameter_value().double_value
        self.bin_drop_lift_wait_sec = max(0.1, self.get_parameter('bin_drop_lift_wait_sec').get_parameter_value().double_value)
        self.bin_drop_extend_wait_sec = max(0.1, self.get_parameter('bin_drop_extend_wait_sec').get_parameter_value().double_value)
        self.bin_drop_open_wait_sec = max(0.1, self.get_parameter('bin_drop_open_wait_sec').get_parameter_value().double_value)
        self.bin_drop_retract_wait_sec = max(0.1, self.get_parameter('bin_drop_retract_wait_sec').get_parameter_value().double_value)
        self.dropoff_backoff_arm_x = self.get_parameter('dropoff_backoff_arm_x').get_parameter_value().double_value
        self.dropoff_backoff_arm_z = self.get_parameter('dropoff_backoff_arm_z').get_parameter_value().double_value
        self.dropoff_backoff_arm_wait_sec = max(0.1, self.get_parameter('dropoff_backoff_arm_wait_sec').get_parameter_value().double_value)
        self.dropoff_lower_after_backoff = self.get_parameter('dropoff_lower_after_backoff').get_parameter_value().bool_value
        self.dropoff_lower_after_backoff_wait_sec = max(0.1, self.get_parameter('dropoff_lower_after_backoff_wait_sec').get_parameter_value().double_value)
        self.dropoff_backoff_enabled = self.get_parameter('dropoff_backoff_enabled').get_parameter_value().bool_value
        self.dropoff_backoff_distance_m = max(0.0, self.get_parameter('dropoff_backoff_distance_m').get_parameter_value().double_value)
        self.dropoff_backoff_speed = max(0.01, self.get_parameter('dropoff_backoff_speed').get_parameter_value().double_value)
        self.dropoff_backoff_min_time_sec = max(0.0, self.get_parameter('dropoff_backoff_min_time_sec').get_parameter_value().double_value)
        self.dropoff_backoff_max_time_sec = max(self.dropoff_backoff_min_time_sec, self.get_parameter('dropoff_backoff_max_time_sec').get_parameter_value().double_value)
        self.dropoff_tof_align_enabled = self.get_parameter('dropoff_tof_align_enabled').get_parameter_value().bool_value
        self.dropoff_tof_threshold_mm = max(20.0, self.get_parameter('dropoff_tof_threshold_mm').get_parameter_value().double_value)
        self.dropoff_tof_side_step_m = max(0.01, self.get_parameter('dropoff_tof_side_step_m').get_parameter_value().double_value)
        self.dropoff_tof_side_speed = max(0.02, self.get_parameter('dropoff_tof_side_speed').get_parameter_value().double_value)
        self.dropoff_tof_side_wait_sec = max(0.05, self.get_parameter('dropoff_tof_side_wait_sec').get_parameter_value().double_value)
        self.dropoff_tof_initial_wait_sec = max(0.05, self.get_parameter('dropoff_tof_initial_wait_sec').get_parameter_value().double_value)
        self.dropoff_tof_max_steps = max(0, self.get_parameter('dropoff_tof_max_steps').get_parameter_value().integer_value)
        self.dropoff_tof_bottle_side_direction = 1.0 if self.get_parameter('dropoff_tof_bottle_side_direction').get_parameter_value().double_value >= 0.0 else -1.0
        self.dropoff_tof_can_side_direction = 1.0 if self.get_parameter('dropoff_tof_can_side_direction').get_parameter_value().double_value >= 0.0 else -1.0
        self.dropoff_tof_forward_margin_m = max(0.0, self.get_parameter('dropoff_tof_forward_margin_m').get_parameter_value().double_value)
        self.dropoff_tof_forward_speed = max(0.02, self.get_parameter('dropoff_tof_forward_speed').get_parameter_value().double_value)
        self.dropoff_tof_forward_min_m = max(0.0, self.get_parameter('dropoff_tof_forward_min_m').get_parameter_value().double_value)
        self.dropoff_tof_forward_max_m = max(self.dropoff_tof_forward_min_m, self.get_parameter('dropoff_tof_forward_max_m').get_parameter_value().double_value)
        self.dropoff_tof_forward_min_time_sec = max(0.0, self.get_parameter('dropoff_tof_forward_min_time_sec').get_parameter_value().double_value)
        self.dropoff_tof_forward_max_time_sec = max(self.dropoff_tof_forward_min_time_sec, self.get_parameter('dropoff_tof_forward_max_time_sec').get_parameter_value().double_value)
        self.dropoff_tof_forward_stop_mm = max(1.0, self.get_parameter('dropoff_tof_forward_stop_mm').get_parameter_value().double_value)
        self.dropoff_tof_debug_enabled = self.get_parameter('dropoff_tof_debug_enabled').get_parameter_value().bool_value
        self.dropoff_tof_clear_history_on_start = self.get_parameter('dropoff_tof_clear_history_on_start').get_parameter_value().bool_value
        self.dropoff_tof_min_fresh_samples = max(1, self.get_parameter('dropoff_tof_min_fresh_samples').get_parameter_value().integer_value)
        self.dropoff_tof_max_sample_age_sec = max(0.05, self.get_parameter('dropoff_tof_max_sample_age_sec').get_parameter_value().double_value)
        self.dropoff_tof_no_fresh_max_wait_sec = max(0.5, self.get_parameter('dropoff_tof_no_fresh_max_wait_sec').get_parameter_value().double_value)
        self.dropoff_tof_near_confirm_reads = max(1, self.get_parameter('dropoff_tof_near_confirm_reads').get_parameter_value().integer_value)
        if self.enforce_vertical_classes_subset:
            before = set(self.VERTICAL_CLASSES)
            self.VERTICAL_CLASSES = self.VERTICAL_CLASSES & self.GRAB_CLASSES
            removed = before - self.VERTICAL_CLASSES
            if removed:
                self.get_logger().warn(
                    f'vertical_classes 中有类别不在 grab_classes 中，已自动移除: {sorted(removed)}'
                )

        overlap_classes = self.BOTTLE_CLASSES & self.CAN_CLASSES
        if overlap_classes:
            self.get_logger().warn(
                f'这些类别同时出现在 bottle_classes 和 can_classes 中，请检查分类配置: {sorted(overlap_classes)}'
            )
        unknown_category_classes = self.GRAB_CLASSES - self.BOTTLE_CLASSES - self.CAN_CLASSES
        if unknown_category_classes:
            self.get_logger().warn(
                f'这些 grab_classes 没有分类，抓到后会默认送到饮料瓶投放点: {sorted(unknown_category_classes)}'
            )
        self.get_logger().info(
            f'分类投放配置：饮料瓶={sorted(self.BOTTLE_CLASSES)} -> '
            f'({self.dropoff_x:.2f}, {self.dropoff_y:.2f}, {self.dropoff_yaw:.2f})；'
            f'易拉罐={sorted(self.CAN_CLASSES)} -> '
            f'({self.can_dropoff_x:.2f}, {self.can_dropoff_y:.2f}, {self.can_dropoff_yaw:.2f})'
        )
        self.get_logger().info(
            f'竖瓶撞击姿态：闭爪={self.collapse_close_gripper_before_impact}，'
            f'arm_x={self.collapse_arm_x:.2f}，高瓶z={self.collapse_arm_z_tall:.3f}，'
            f'矮瓶z={self.collapse_arm_z_short:.3f}，恢复姿态=({self.collapse_restore_arm_x:.2f}, {self.collapse_restore_arm_z:.2f})；'
            f'分段ToF靠近={self.collapse_tof_staged_approach_enabled}，阈值={self.collapse_approach_threshold_mm:.0f}mm，'
            f'单步={self.collapse_approach_step_m:.2f}m，最终距离限制=[{self.collapse_final_min_distance_m:.2f}, {self.collapse_final_max_distance_m:.2f}]m；'
            f'旧模式固定撞击距离={self.collapse_use_fixed_impact_distance}，fixed={self.collapse_fixed_impact_distance_m:.2f}m，'
            f'ToF增益={self.collapse_tof_distance_gain:.2f}'
        )
        self.get_logger().info(
            f'收纳盒投放配置：enabled={self.bin_drop_enabled}；'
            f'夹取后立即抬高运输：饮料瓶盒高度 z={self.bottle_bin_drop_arm_z:.2f}m，易拉罐盒高度 z={self.can_bin_drop_arm_z:.2f}m；'
            f'运输抬臂 x={self.bin_drop_arm_lift_x:.2f}，到投放点伸入 x={self.bin_drop_arm_extend_x:.2f}，'
            f'投放后收回到 ({self.bin_drop_arm_retract_x:.2f}, {self.bin_drop_arm_retract_z:.2f})'
        )
        self.get_logger().info(
            f'投放后退配置：enabled={self.dropoff_backoff_enabled}，'
            f'后退前抬臂/收回姿态=({self.dropoff_backoff_arm_x:.2f}, {self.dropoff_backoff_arm_z:.2f})，'
            f'后退距离={self.dropoff_backoff_distance_m:.2f}m，速度={self.dropoff_backoff_speed:.2f}m/s，'
            f'时间限制=[{self.dropoff_backoff_min_time_sec:.1f}, {self.dropoff_backoff_max_time_sec:.1f}]s，'
            f'后退后降臂={self.dropoff_lower_after_backoff}'
        )
        self.get_logger().info(
            f'投放点 ToF 对准配置：enabled={self.dropoff_tof_align_enabled}，'
            f'阈值={self.dropoff_tof_threshold_mm:.0f}mm，横移步长={self.dropoff_tof_side_step_m:.2f}m，'
            f'横移速度={self.dropoff_tof_side_speed:.2f}m/s，最大步数={self.dropoff_tof_max_steps}；'
            f'饮料瓶方向={self.dropoff_tof_bottle_side_direction:+.0f}(右移默认-1)，'
            f'易拉罐方向={self.dropoff_tof_can_side_direction:+.0f}(左移默认+1)；'
            f'对准后前进=ToF闭环直到距离≤{self.dropoff_tof_forward_stop_mm:.0f}mm，'
            f'前进速度={self.dropoff_tof_forward_speed:.2f}m/s，超时={self.dropoff_tof_forward_max_time_sec:.2f}s；'
            f'v31调试={self.dropoff_tof_debug_enabled}，清空旧ToF={self.dropoff_tof_clear_history_on_start}，'
            f'新鲜样本≥{self.dropoff_tof_min_fresh_samples}，样本最大年龄={self.dropoff_tof_max_sample_age_sec:.2f}s，'
            f'近距离确认={self.dropoff_tof_near_confirm_reads}次；'
            f'V32前进阶段=20Hz持续发布cmd_vel。'
        )
        self.get_logger().info(
            f'V33覆盖路径安全配置：op_width={self.coverage_op_width:.2f}m，cell腐蚀={self.coverage_cell_erosion_m:.2f}m，'
            f'端点内缩={self.coverage_endpoint_trim_m:.2f}m，goal_clearance≥{self.coverage_min_clearance_m:.2f}m，'
            f'swath_clearance≥{self.coverage_swath_min_clearance_m:.2f}m，验证swath={self.coverage_validate_swath_clearance}；'
            f'主连通区域={self.coverage_select_main_component}，优先机器人所在区域={self.coverage_prefer_robot_component}，'
            f'拒绝接触地图边界区域={self.coverage_reject_border_touching_components}；'
            f'V34安全栅格规划器={self.coverage_use_grid_planner}，axis={self.coverage_grid_axis}，最短段={self.coverage_grid_min_segment_m:.2f}m；'
            f'内部障碍物keepout={self.coverage_inner_obstacle_keepout_m:.2f}m，near_clearance={self.coverage_near_obstacle_min_clearance_m:.2f}m。'
        )
        self.get_logger().info(
            f'撞倒后抓取补偿配置：dynamic_x={self.post_collapse_dynamic_grab_x}，'
            f'普通抓取 x={self.grab_arm_x:.3f}，撞倒后近距 x={self.post_collapse_grab_arm_x_near:.3f}，'
            f'撞倒后偏上/偏远 x={self.post_collapse_grab_arm_x_far:.3f}，'
            f'偏上阈值={self.post_collapse_far_y_threshold_px:.0f}px，过远保护={self.post_collapse_too_far_y_px:.0f}px，'
            f'偏上时禁止继续前推={self.post_collapse_block_forward_when_upper}；'
            f'v29前后接受范围=[-{self.post_collapse_y_upper_accept_px:.0f}, +{self.post_collapse_y_lower_accept_px:.0f}]px，'
            f'vx死区={self.post_collapse_vx_deadband_px:.0f}px，vx_scale={self.post_collapse_vx_scale:.2f}，vx_max={self.post_collapse_vx_max:.3f}'
        )

        # YOLO 类别名 -> 中文目标名。语音播报和日志都会使用这个映射。
        self.TARGET_DISPLAY_NAMES = {
            'asamu': '阿萨姆奶茶',
            'kele-bottle': '可口可乐',
            'kele-metal': '崂山可乐',
            'kuang': '崂山矿泉水',
            'mozhua': '魔爪',
            'tea': '东方树叶',
            'xuebi-bottle': '瓶装雪碧',
            'xuebi-metal': '罐装雪碧',
        }

        # 语音播报 ID。目标检测语音使用新固件统一地址，其余事件地址保持原逻辑。
        # 新固件语音 ID：所有“检测到xxx”统一替换为“检测到目标”。
        # 协议帧：AA 55 FF 13 FB，对应 speak(ASR_ANNOUNCER, 0x13)。
        self.VOICE_TARGET_IDS = {
            'kele-metal': 0x13,
            'tea': 0x13,
            'xuebi-metal': 0x13,
            'mozhua': 0x13,
            'asamu': 0x13,
            'kele-bottle': 0x13,
            'kuang': 0x13,
            'xuebi-bottle': 0x13,
        }
        self.VOICE_EVENT_IDS = {
            'go_bottle_area': 0x09,     # 正在前往塑料瓶回收区
            'go_can_area': 0x0A,        # 正在前往易拉罐回收区
            'start_cleaning': 0x0B,     # 开始清理
            'end_cleaning': 0x0C,       # 结束清理
            'go_start': 0x0D,           # 正在前往起始点
            'return_breakpoint': 0x0E,  # 正在返回间断点
            'route_ready': 0x0F,        # 已确定导航路线
            'start_grab': 0x14,         # 定位成功，开始抓取
            'too_far': 0x15,            # 检测异常，无法抓取
            'grab_done': 0x12,          # 抓取结束
        }

        # 地图安全投影缓存，在 get_clean_cell_from_map() 中初始化
        self.map_resolution = None
        self.map_origin = None
        self.map_height = None
        self.map_width = None
        self.clearance_map_m = None
        self.inner_obstacle_mask = None
        self.inner_obstacle_clearance_m = None

        # ---------- ROS 通信 ----------
        self.bridge = CvBridge()
        self.sub_internal_cam = self.create_subscription(Image, '/camera/image_color', self.internal_cam_cb, 1)
        self.sub_external_cam = self.create_subscription(Image, '/external_cam/image', self.external_cam_cb, 1)
        self.sub_tof = self.create_subscription(Range, '/range_0', self.tof_cb, 10)
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, 'coverage_preview_path', 10)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.arm_client = ActionClient(self, MoveArm, '/move_arm')
        self.gripper_client = ActionClient(self, GripperControl, '/gripper')

        # TF：用于记录“被打断的位置”和返回该位置
        self.tf_buffer = None
        self.tf_listener = None
        if tf2_ros is not None:
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        else:
            self.get_logger().warn('未能导入 tf2_ros，将无法用当前位置作为断点，只能退回到当前航点。')

        # ---------- 视觉模型 ----------
        model_collapse_path = self.get_parameter('model_collapse_path').get_parameter_value().string_value
        model_grab_path = self.get_parameter('model_grab_path').get_parameter_value().string_value
        self.get_logger().info('正在加载 YOLO 模型...')
        self.model_collapse = YOLO(model_collapse_path)
        self.model_grab = YOLO(model_grab_path)

        self.get_logger().info(
            f'类别配置：内置可夹取={sorted(self.GRAB_CLASSES)}；'
            f'强制躺瓶={sorted(self.FORCE_LYING_CLASSES)}；'
            f'外置竖瓶触发={sorted(self.VERTICAL_CLASSES)}；'
            f'竖瓶宽高比阈值 h/w>={self.vertical_min_aspect_ratio:.2f}'
        )

        # ---------- 覆盖导航变量 ----------
        self.waypoints = []
        self.current_wp_idx = 0
        self.goal_handle = None
        self.nav_mode = None
        self.mission_started = False
        self.breakpoint_pose: Optional[PoseStamped] = None

        # ---------- 抓取/撞击变量，基本沿用 1.py ----------
        self.task_state = TASK_IDLE
        self.current_tof_dist_mm = int(self.tof_default_mm)
        self.tof_history = deque(maxlen=self.tof_filter_window)
        self.last_valid_tof_time = 0.0
        self.REQUIRED_ALIGNED_FRAMES = self.grab_required_aligned_frames
        self.aligned_grab_count = 0
        self.aligned_collapse_count = 0
        self.lost_patience = 0
        self.seek_lost_frames = 0
        self.MAX_SEEK_LYING_FRAMES = 180
        self.collapse_approach_steps = 0
        self.dropoff_tof_align_steps = 0
        self.dropoff_tof_last_distance_mm = None
        self.dropoff_tof_align_start_time = None
        self.dropoff_tof_near_confirm_count = 0
        self.dropoff_tof_session_id = 0
        self.dropoff_tof_forward_end_time = 0.0
        self.dropoff_tof_forward_last_log_time = 0.0

        self.locked_grab_cls = None
        self.locked_collapse_cls = None
        # 当前夹在爪子里的目标类别和分类。分类投放时使用。
        self.current_carry_cls = None
        self.current_carry_category = None
        self._last_detection_log_time = {}
        # v12：竖瓶撞倒后，保留“刚才被撞倒的类别”，让内置相机重捕获时优先找它。
        self.expected_lie_cls_after_collapse = None
        self.grab_from_collapse = False
        self.post_collapse_reseek_count = 0
        self.anchor_tx, self.anchor_ty = None, None
        self.MAX_TRACKING_DIST = self.grab_tracking_max_dist_px
        self.collapse_smooth_tx = None
        self.collapse_align_start_time = None
        self.smooth_tx, self.smooth_ty, self.smooth_angle = None, None, None
        self.current_grab_arm_x = self.grab_arm_x
        self.current_grab_err_y = None
        self.ALPHA = 0.25
        self.z_locked = False
        self.grab_align_start_time = None

        # 覆盖导航/搜索阶段的“候选目标连续确认”缓存。
        # 只有连续若干帧识别到同一类别、位置接近的候选目标，才会真正打断 Nav2。
        self.lie_confirm_count = 0
        self.lie_pending_cls = None
        self.lie_pending_tx = None
        self.lie_pending_ty = None
        self.lie_miss_count = 0
        self.lie_candidate_brake_count = 0
        self.grab_tracking_miss_count = 0
        self.grab_aligned_miss_count = 0
        self.vertical_confirm_count = 0
        self.vertical_pending_cls = None
        self.vertical_pending_tx = None
        self.vertical_pending_ty = None
        self.trigger_cooldown_until = 0.0

        self.pid_yaw_collapse = PID(kp=0.12, ki=0.01, kd=0.005)
        self.pid_x_grab = PIDController(kp=0.002, ki=0.0002, kd=0.0005, min_out=0.015, max_out=0.1)
        self.pid_y_grab = PIDController(kp=0.002, ki=0.0002, kd=0.0005, min_out=0.015, max_out=0.1)
        self.pid_z_grab = PIDController(kp=0.5, ki=0.05, kd=0.05, min_out=self.grab_z_min_out, max_out=self.grab_z_max_out)

        self.action_in_progress = False
        self.is_inferencing = False

        # ---------- 语音播报状态 ----------
        self.asr_module = None
        self.voice_queue = deque(maxlen=self.voice_queue_max_len)
        self.voice_last_sent_time = 0.0
        self.voice_recent_keys = {}
        self.voice_timer = None
        self.init_voice_module()

        # ---------- 初始化 ----------
        self.get_logger().info('等待动作服务器连接...')
        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().warn('尚未检测到 Nav2 navigate_to_pose，仍会生成路径预览。')
        if not self.arm_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('无法连接到 /move_arm 动作服务器')
        if not self.gripper_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('无法连接到 /gripper 动作服务器')

        self.send_arm_goal(0.16, 0.10)
        self.send_gripper_goal(1, 0.5)  # 1: 张开，2: 闭合，沿用你的原代码约定

        self.generate_and_preview_path()

        if self.start_requires_g:
            self.get_logger().info('轨迹已生成。请在 RViz2 确认后输入 G 并回车开始任务。')
            self.confirm_timer = self.create_timer(1.0, self.wait_for_user_confirmation)
        else:
            self.start_coverage_mission()

    # =========================
    # 通用底层动作
    # =========================
    def get_string_set_param(self, name: str):
        """读取 ROS 参数中的字符串数组，并转换成去空白的 set。"""
        raw_value = self.get_parameter(name).value
        if raw_value is None:
            return set()
        if isinstance(raw_value, str):
            items = [item.strip() for item in raw_value.split(',')]
        else:
            items = [str(item).strip() for item in raw_value]
        return {item for item in items if item}

    def init_voice_module(self):
        """初始化语音播报模块。

        注意：相机识别候选阶段不播报，只有确认锁定并准备对准/抓取时才把目标播报加入队列，
        避免因为误检测导致反复语音提示。
        """
        if not self.voice_enabled:
            self.get_logger().info('语音播报已关闭：voice_enabled=False')
            return
        if smbus is None:
            self.get_logger().warn('语音播报不可用：未找到 smbus 模块。需要在机器人端安装 python3-smbus 或对应库。')
            return

        try:
            self.asr_module = ASRModule(self.voice_i2c_address, bus=self.voice_i2c_bus)
            if self.voice_startup_init:
                # 来自 test.py：开启播报 [0x09, 0x00]，设置音量 [0x07, 0x00]。
                # 这里必须沿用 test.py 的 0.5s 级别延时；太短时模块可能收到 I2C 包但没来得及切换状态。
                ok_enable = self.asr_module.wire_write_data_array(ASR_SPEAK_ADDR, [0x09, 0x00], 2)
                self.get_logger().info(f'语音初始化：开启播报指令发送 {"成功" if ok_enable else "失败"}')
                time.sleep(self.voice_init_delay_sec)
                ok_volume = self.asr_module.wire_write_data_array(ASR_SPEAK_ADDR, [self.voice_volume_cmd, 0x00], 2)
                self.get_logger().info(f'语音初始化：音量指令 0x{self.voice_volume_cmd:02X} 发送 {"成功" if ok_volume else "失败"}')
                time.sleep(self.voice_init_delay_sec)
            self.voice_timer = self.create_timer(0.10, self.process_voice_queue)
            self.get_logger().info(
                f'语音播报模块已启用：I2C bus={self.voice_i2c_bus}，address=0x{self.voice_i2c_address:02X}，'
                f'volume_cmd=0x{self.voice_volume_cmd:02X}，speech_gap={self.voice_speech_gap_sec:.1f}s，'
                f'init_delay={self.voice_init_delay_sec:.2f}s'
            )
            if self.voice_self_test_on_start:
                # 直接播报一次，绕过队列和 ROS timer，用来判断 integrated 节点本身是否能驱动语音模块。
                test_id = self.VOICE_EVENT_IDS.get('route_ready', 0x0F)
                ok_test = self.asr_module.speak(ASR_ANNOUNCER, test_id)
                self.voice_last_sent_time = time.time()
                self.voice_recent_keys['event:route_ready'] = self.voice_last_sent_time
                self.get_logger().info(
                    f'语音启动自检：已直接发送“已确定导航路线” ID=0x{test_id:02X}，结果={"成功" if ok_test else "失败"}'
                )
        except Exception as e:
            self.asr_module = None
            self.get_logger().warn(f'语音播报模块初始化失败，后续将只打印日志不播报：{e}')

    def process_voice_queue(self):
        if self.asr_module is None or not self.voice_queue:
            return
        now = time.time()
        if now - self.voice_last_sent_time < self.voice_speech_gap_sec:
            return

        cmd, speech_id, text = self.voice_queue.popleft()
        ok = self.asr_module.speak(cmd, speech_id)
        self.voice_last_sent_time = now
        if ok:
            self.get_logger().info(f'语音播报：{text} (ID=0x{speech_id:02X})')
        else:
            self.get_logger().warn(f'语音播报发送失败：{text} (ID=0x{speech_id:02X})')

    def queue_voice(self, speech_id: Optional[int], text: str, key: Optional[str] = None, repeat_cooldown_sec: Optional[float] = None):
        if self.asr_module is None or speech_id is None:
            return
        now = time.time()
        if repeat_cooldown_sec is None:
            repeat_cooldown_sec = self.voice_repeat_cooldown_sec
        if key:
            last = self.voice_recent_keys.get(key, 0.0)
            if repeat_cooldown_sec > 0.0 and now - last < repeat_cooldown_sec:
                return
            self.voice_recent_keys[key] = now
        self.voice_queue.append((ASR_ANNOUNCER, int(speech_id), text))
        if self.voice_log_enqueue:
            self.get_logger().info(f'语音入队：{text} (ID=0x{int(speech_id):02X}, queue={len(self.voice_queue)})')

    def speak_event(self, event_key: str, repeat_cooldown_sec: Optional[float] = None):
        speech_id = self.VOICE_EVENT_IDS.get(event_key)
        event_text_map = {
            'go_bottle_area': '正在前往塑料瓶回收区',
            'go_can_area': '正在前往易拉罐回收区',
            'start_cleaning': '开始清理',
            'end_cleaning': '结束清理',
            'go_start': '正在前往起始点',
            'return_breakpoint': '正在返回间断点',
            'route_ready': '已确定导航路线',
            'start_grab': '定位成功，开始抓取',
            'too_far': '检测异常，无法抓取',
            'grab_done': '抓取结束',
        }
        self.queue_voice(
            speech_id,
            event_text_map.get(event_key, event_key),
            key=f'event:{event_key}',
            repeat_cooldown_sec=repeat_cooldown_sec,
        )

    def speak_detected_target(self, cls_name: Optional[str], repeat_cooldown_sec: Optional[float] = None):
        """播报已确认锁定的目标具体类型。

        只在已经确认要处理该目标时调用，不在候选帧里调用。
        """
        if not cls_name:
            return
        speech_id = self.VOICE_TARGET_IDS.get(cls_name)
        display_name = self.target_display_name(cls_name)
        self.queue_voice(
            speech_id,
            '检测到目标',
            key=f'target:{cls_name}',
            repeat_cooldown_sec=repeat_cooldown_sec,
        )

    def destroy_timer_safe(self, name: str):
        timer = getattr(self, name, None)
        if timer is not None:
            try:
                self.destroy_timer(timer)
            except Exception:
                pass
            setattr(self, name, None)

    def tof_cb(self, msg: Range):
        # ToF 偶发跳变会直接导致撞击距离忽短忽长；这里只接收合理范围内的样本，
        # 撞击时再取最近样本的中值，而不是使用单帧读数。
        if msg.range < msg.max_range:
            dist_mm = float(msg.range * 1000.0)
            if self.tof_valid_min_mm <= dist_mm <= self.tof_valid_max_mm:
                self.current_tof_dist_mm = int(dist_mm)
                self.tof_history.append(dist_mm)
                self.last_valid_tof_time = time.time()

    def get_filtered_tof_mm(self) -> int:
        if self.tof_history:
            return int(float(np.median(np.array(self.tof_history, dtype=np.float32))))
        return int(self.current_tof_dist_mm if self.current_tof_dist_mm else self.tof_default_mm)

    def drive_chassis(self, vx=0.0, vy=0.0, vz=0.0):
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        # 沿用 1.py 中 vz * 0.02 的比例换算
        msg.angular.z = float(vz * 0.02)
        self.pub_cmd_vel.publish(msg)

    def send_arm_goal(self, target_x_m, target_z_m):
        goal_msg = MoveArm.Goal()
        goal_msg.x = float(target_x_m)
        goal_msg.z = float(target_z_m)
        goal_msg.relative = False
        self.arm_client.send_goal_async(goal_msg)

    def send_gripper_goal(self, target_state, power=0.5):
        goal_msg = GripperControl.Goal()
        goal_msg.target_state = int(target_state)
        goal_msg.power = float(power)
        self.gripper_client.send_goal_async(goal_msg)

    # =========================
    # 覆盖路径生成，来自 stadium_coverage_node
    # =========================
    def wait_for_user_confirmation(self):
        if self.mission_started:
            return
        i, _, _ = select.select([sys.stdin], [], [], 0.1)
        if i:
            user_input = sys.stdin.readline().strip()
            if user_input.upper() == 'G':
                self.destroy_timer_safe('confirm_timer')
                self.start_coverage_mission()

    def start_coverage_mission(self):
        if not self.waypoints:
            self.get_logger().error('没有可执行的覆盖航点，任务无法启动。')
            return
        self.mission_started = True
        self.task_state = TASK_COVERAGE_NAV
        self.get_logger().info('开始全覆盖导航；视觉检测将作为高优先级打断。')
        self.speak_event('start_cleaning', repeat_cooldown_sec=30.0)
        self.send_next_coverage_goal()

    def select_main_coverage_component(self, coverage_binary: np.ndarray) -> np.ndarray:
        """V33：只保留一个主覆盖连通区域，避免新场地地图外部白色噪声参与路径生成。

        优先选择机器人当前所在的自由连通区域；如果 TF 暂时不可用，则选择不接触地图边界的最大区域。
        如果过滤过严导致没有候选，则自动回退到最大连通区域，避免完全没有路径。
        """
        if not self.coverage_select_main_component:
            return coverage_binary

        free = (coverage_binary > 0).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(free, connectivity=8)
        if num_labels <= 1:
            return coverage_binary

        min_area_px = 1
        if self.map_resolution and self.map_resolution > 0:
            min_area_px = max(1, int(round(self.coverage_min_component_area_m2 / (self.map_resolution ** 2))))

        all_candidates = []
        non_border_candidates = []
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area_px:
                continue
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            ww = int(stats[label, cv2.CC_STAT_WIDTH])
            hh = int(stats[label, cv2.CC_STAT_HEIGHT])
            touches_border = (x <= 0 or y <= 0 or x + ww >= self.map_width - 1 or y + hh >= self.map_height - 1)
            all_candidates.append((label, area, touches_border))
            if not touches_border:
                non_border_candidates.append((label, area, touches_border))

        if not all_candidates:
            self.get_logger().warn('V33覆盖连通区域筛选：没有找到满足面积要求的区域，保留原 coverage_binary。')
            return coverage_binary

        candidates = non_border_candidates if (self.coverage_reject_border_touching_components and non_border_candidates) else all_candidates
        selected_label = None
        selected_reason = ''

        robot_pose = None
        if self.coverage_prefer_robot_component:
            robot_pose = self.get_robot_pose_in_map()
        if robot_pose is not None:
            pix = self.world_to_map_pixel(robot_pose.pose.position.x, robot_pose.pose.position.y)
            candidate_labels = {c[0] for c in candidates}
            if pix is not None:
                px, py = pix
                robot_label = int(labels[py, px])
                if robot_label in candidate_labels:
                    selected_label = robot_label
                    selected_reason = '机器人当前位置所在区域'
                elif self.coverage_component_robot_fallback_to_nearest:
                    # 机器人可能正好在腐蚀后的边界外，退而求其次选择质心离机器人最近的候选区域。
                    best_label = None
                    best_d2 = None
                    for label, area, touches in candidates:
                        cx, cy = centroids[label]
                        d2 = (float(cx) - px) ** 2 + (float(cy) - py) ** 2
                        if best_d2 is None or d2 < best_d2:
                            best_d2 = d2
                            best_label = label
                    if best_label is not None:
                        selected_label = int(best_label)
                        selected_reason = '离机器人最近的主区域'

        if selected_label is None:
            selected_label = int(max(candidates, key=lambda item: item[1])[0])
            selected_reason = '最大非边界区域' if candidates is non_border_candidates else '最大区域'

        selected_area_px = int(stats[selected_label, cv2.CC_STAT_AREA])
        selected_area_m2 = selected_area_px * (self.map_resolution ** 2 if self.map_resolution else 0.0)
        kept = np.zeros_like(coverage_binary, dtype=np.uint8)
        kept[labels == selected_label] = 255
        self.get_logger().info(
            f'V33覆盖连通区域筛选：选择 label={selected_label}，原因={selected_reason}，'
            f'面积≈{selected_area_m2:.2f}m²，候选数={len(candidates)}/{len(all_candidates)}。'
        )
        return kept


    def prepare_coverage_binary_from_map(self, yaml_path, pgm_path) -> np.ndarray:
        """V34：从地图直接生成安全覆盖栅格，不构造 Fields2Cover 多边形。

        这样可以避开新场地地图轮廓自交导致的 GEOS/Fields2Cover TopologyException 和段错误。
        返回值为 0/255 二值图；非零区域就是允许生成覆盖线的安全区域。
        """
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
            res = config.get('resolution', 0.05)
            origin = config.get('origin', [0.0, 0.0, 0.0])

        img = cv2.imread(pgm_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'无法读取地图文件: {pgm_path}')
        h, w = img.shape
        _, binary = cv2.threshold(img, 250, 255, cv2.THRESH_BINARY)

        self.map_resolution = float(res)
        self.map_origin = origin
        self.map_height = int(h)
        self.map_width = int(w)

        free_mask = (binary > 0).astype(np.uint8)
        self.clearance_map_m = cv2.distanceTransform(free_mask, cv2.DIST_L2, 5) * float(res)

        # 提取内部障碍物孔洞，用于后续 keepout 和障碍物旁短碎片过滤。
        raw_contours, raw_hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        self.inner_obstacle_mask = np.zeros_like(binary, dtype=np.uint8)
        if raw_contours and raw_hierarchy is not None:
            raw_max_idx = int(np.argmax([cv2.contourArea(c) for c in raw_contours]))
            for i, c in enumerate(raw_contours):
                if i != raw_max_idx and raw_hierarchy[0][i][3] == raw_max_idx and cv2.contourArea(c) > 20:
                    cv2.drawContours(self.inner_obstacle_mask, [c], -1, 255, thickness=-1)

        if np.count_nonzero(self.inner_obstacle_mask) > 0:
            obstacle_free = (self.inner_obstacle_mask == 0).astype(np.uint8)
            self.inner_obstacle_clearance_m = cv2.distanceTransform(obstacle_free, cv2.DIST_L2, 5) * float(res)
        else:
            self.inner_obstacle_clearance_m = None

        coverage_binary = binary.copy()

        # 先把自由区向内腐蚀，避免路线贴墙/贴障碍物。
        erosion_px = int(round(self.coverage_cell_erosion_m / float(res))) if float(res) > 0 else 0
        if erosion_px > 0:
            kernel_size = 2 * erosion_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            eroded = cv2.erode(binary, kernel, iterations=1)
            if np.count_nonzero(eroded) > 100:
                coverage_binary = eroded
                self.get_logger().info(f'V34覆盖区域已向内腐蚀 {self.coverage_cell_erosion_m:.2f}m，用于避开墙边/障碍膨胀层。')
            else:
                self.get_logger().warn('coverage_cell_erosion_m 过大导致可覆盖区域几乎为空，已退回未腐蚀地图。')

        # 对内部障碍物再额外扩大安全圈。
        keepout_px = int(round(self.coverage_inner_obstacle_keepout_m / float(res))) if float(res) > 0 else 0
        if keepout_px > 0 and np.count_nonzero(self.inner_obstacle_mask) > 0:
            kernel_size = 2 * keepout_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            inner_keepout = cv2.dilate(self.inner_obstacle_mask, kernel, iterations=1)
            coverage_binary[inner_keepout > 0] = 0
            self.get_logger().info(
                f'V34内部障碍物额外保留 {self.coverage_inner_obstacle_keepout_m:.2f}m 安全圈。'
            )

        coverage_binary = self.select_main_coverage_component(coverage_binary)

        # 最终再用 clearance_map_m 做一次硬过滤，保证整条覆盖线所在像素本身足够安全。
        if self.clearance_map_m is not None and self.coverage_swath_min_clearance_m > 0.0:
            clearance_safe = (self.clearance_map_m >= self.coverage_swath_min_clearance_m).astype(np.uint8) * 255
            before = int(np.count_nonzero(coverage_binary))
            coverage_binary = cv2.bitwise_and(coverage_binary, clearance_safe)
            after = int(np.count_nonzero(coverage_binary))
            self.get_logger().info(
                f'V34按 swath_clearance≥{self.coverage_swath_min_clearance_m:.2f}m 二次过滤覆盖栅格：{before}->{after} 像素。'
            )

        # 轻微开运算去掉毛刺，避免生成很短/很乱的碎线。
        if np.count_nonzero(coverage_binary) > 100:
            k = max(1, int(round(0.05 / max(float(res), 1e-6))))
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1, 2 * k + 1))
            opened = cv2.morphologyEx(coverage_binary, cv2.MORPH_OPEN, kernel, iterations=1)
            if np.count_nonzero(opened) > 100:
                coverage_binary = opened

        if np.count_nonzero(coverage_binary) <= 100:
            raise RuntimeError('V34安全覆盖栅格几乎为空，请减小 coverage_cell_erosion_m / coverage_swath_min_clearance_m / coverage_inner_obstacle_keepout_m')

        return coverage_binary

    def _extract_grid_segments_for_axis(self, safe_binary: np.ndarray, axis: str):
        """从安全栅格中按行或列提取连续安全线段。axis='row' 或 'col'。"""
        res = float(self.map_resolution)
        ys, xs = np.nonzero(safe_binary > 0)
        if len(xs) == 0:
            return []

        step_px = max(1, int(round(self.coverage_op_width / max(res, 1e-6))))
        trim_px_default = max(0, int(round(self.coverage_endpoint_trim_m / max(res, 1e-6))))
        min_len_px = max(2, int(round(max(self.coverage_min_swath_length_m, self.coverage_grid_min_segment_m) / max(res, 1e-6))))

        segments = []
        row_or_col_values = None
        if axis == 'row':
            start_v, end_v = int(ys.min()), int(ys.max())
            row_or_col_values = list(range(end_v, start_v - 1, -step_px))
        else:
            start_v, end_v = int(xs.min()), int(xs.max())
            row_or_col_values = list(range(start_v, end_v + 1, step_px))

        if not row_or_col_values:
            return []

        # 让第一条线不要恰好落在边界上，而是尽量落在一个步宽的中间。
        if len(row_or_col_values) > 1:
            offset = step_px // 2
            row_or_col_values = [max(start_v, v - offset) for v in row_or_col_values]

        stripe_index = 0
        for v in row_or_col_values:
            if axis == 'row':
                arr = safe_binary[v, :] > 0
            else:
                arr = safe_binary[:, v] > 0
            idx = np.flatnonzero(arr)
            if len(idx) == 0:
                continue

            breaks = np.where(np.diff(idx) > 1)[0]
            run_starts = [0] + [int(b + 1) for b in breaks]
            run_ends = [int(b) for b in breaks] + [len(idx) - 1]
            runs = []
            for s_i, e_i in zip(run_starts, run_ends):
                a = int(idx[s_i])
                b = int(idx[e_i])
                raw_len = b - a
                if raw_len < min_len_px:
                    continue
                local_trim = min(trim_px_default, max(0, (raw_len - min_len_px) // 2))
                a_t = a + local_trim
                b_t = b - local_trim
                if b_t - a_t < min_len_px:
                    continue
                runs.append((a_t, b_t))

            if not runs:
                continue

            reverse = (stripe_index % 2 == 1)
            stripe_index += 1
            runs = sorted(runs, key=lambda r: r[0], reverse=reverse)
            for a_t, b_t in runs:
                if axis == 'row':
                    if reverse:
                        p1 = self.map_pixel_to_world(b_t, int(v))
                        p2 = self.map_pixel_to_world(a_t, int(v))
                    else:
                        p1 = self.map_pixel_to_world(a_t, int(v))
                        p2 = self.map_pixel_to_world(b_t, int(v))
                else:
                    if reverse:
                        p1 = self.map_pixel_to_world(int(v), b_t)
                        p2 = self.map_pixel_to_world(int(v), a_t)
                    else:
                        p1 = self.map_pixel_to_world(int(v), a_t)
                        p2 = self.map_pixel_to_world(int(v), b_t)
                sx, sy = p1
                ex, ey = p2
                yaw = math.atan2(ey - sy, ex - sx)
                segments.append((sx, sy, ex, ey, yaw))
        return segments

    def _score_grid_segments(self, segments) -> float:
        if not segments:
            return -1e18
        total_len = 0.0
        transition_len = 0.0
        prev_end = None
        for sx, sy, ex, ey, yaw in segments:
            total_len += math.hypot(ex - sx, ey - sy)
            if prev_end is not None:
                transition_len += math.hypot(sx - prev_end[0], sy - prev_end[1])
            prev_end = (ex, ey)
        # 覆盖长度越大越好，跳转距离越短越好，段数过多略微惩罚。
        return total_len - 0.35 * transition_len - 0.08 * len(segments)

    def generate_grid_coverage_path(self) -> bool:
        """V34默认覆盖规划：基于安全栅格直接生成行/列式覆盖线，完全绕过 Fields2Cover。"""
        self.get_logger().info('V34使用安全栅格覆盖规划器生成覆盖航点，绕过 Fields2Cover 多边形拓扑处理。')
        try:
            safe_binary = self.prepare_coverage_binary_from_map(self.map_yaml, self.map_pgm)
        except Exception as e:
            self.get_logger().error(f'V34安全栅格地图解析异常: {e}')
            return False

        axes = ['row', 'col'] if self.coverage_grid_axis == 'auto' else [self.coverage_grid_axis]
        candidates = []
        for axis in axes:
            segs = self._extract_grid_segments_for_axis(safe_binary, axis)
            candidates.append((self._score_grid_segments(segs), axis, segs))
            self.get_logger().info(f'V34栅格覆盖候选 axis={axis}: segments={len(segs)} score={self._score_grid_segments(segs):.2f}')

        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_axis, segments = candidates[0]
        if not segments:
            self.get_logger().error('V34安全栅格规划没有生成任何可用线段，请降低安全距离或 op_width。')
            return False

        self.waypoints.clear()
        rviz_path = Path()
        rviz_path.header.frame_id = self.map_frame
        rviz_path.header.stamp = self.get_clock().now().to_msg()

        skipped_unsafe = 0
        projected_goals = 0
        for sx, sy, ex, ey, yaw in segments:
            safe_points = []
            for raw_x, raw_y in [(sx, sy), (ex, ey)]:
                before_clearance = self.clearance_at_world(raw_x, raw_y)
                projected = self.project_to_safe_goal(raw_x, raw_y)
                if projected is None:
                    skipped_unsafe += 1
                    safe_points.append(None)
                    continue
                safe_x, safe_y, after_clearance = projected
                if math.hypot(safe_x - raw_x, safe_y - raw_y) > 1e-3 or after_clearance > before_clearance + 1e-3:
                    projected_goals += 1
                safe_points.append((safe_x, safe_y))

            if any(p is None for p in safe_points):
                continue

            pose_start = self.make_coverage_pose(safe_points[0][0], safe_points[0][1], yaw)
            pose_end = self.make_coverage_pose(safe_points[1][0], safe_points[1][1], yaw)
            for pose in [pose_start, pose_end]:
                if self.waypoints:
                    last = self.waypoints[-1].pose.position
                    if math.hypot(pose.pose.position.x - last.x, pose.pose.position.y - last.y) < 0.05:
                        continue
                self.waypoints.append(pose)
                rviz_path.poses.append(pose)

        self.path_pub.publish(rviz_path)
        self.path_pub_timer = self.create_timer(2.0, lambda: self.path_pub.publish(rviz_path))
        self.get_logger().info(
            f'V34安全栅格覆盖航点生成完毕：axis={best_axis}，segments={len(segments)}，航点={len(self.waypoints)}；'
            f'op_width={self.coverage_op_width:.2f}m，cell腐蚀={self.coverage_cell_erosion_m:.2f}m，'
            f'swath_clearance≥{self.coverage_swath_min_clearance_m:.2f}m，端点投影={projected_goals}，不安全端点={skipped_unsafe}。'
        )
        self.speak_event('route_ready', repeat_cooldown_sec=30.0)
        return len(self.waypoints) > 0

    def get_clean_cell_from_map(self, yaml_path, pgm_path):
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
            res = config.get('resolution', 0.05)
            origin = config.get('origin', [0.0, 0.0, 0.0])

        img = cv2.imread(pgm_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'无法读取地图文件: {pgm_path}')
        h, w = img.shape
        _, binary = cv2.threshold(img, 250, 255, cv2.THRESH_BINARY)

        # 供覆盖航点安全投影使用：白色区域视为可通行，距离变换给出到最近障碍/未知区的距离。
        self.map_resolution = float(res)
        self.map_origin = origin
        self.map_height = int(h)
        self.map_width = int(w)
        free_mask = (binary > 0).astype(np.uint8)
        self.clearance_map_m = cv2.distanceTransform(free_mask, cv2.DIST_L2, 5) * float(res)

        # 先从原始自由区轮廓中提取“内部障碍物孔洞”。
        # 这些孔洞通常就是场地中间的柱子/障碍物。v4 会专门扩大这些孔洞，
        # 并过滤它们周围的短碎片 swath，减少机器人在障碍物附近绕圈。
        raw_contours, raw_hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        self.inner_obstacle_mask = np.zeros_like(binary, dtype=np.uint8)
        if raw_contours and raw_hierarchy is not None:
            raw_max_idx = int(np.argmax([cv2.contourArea(c) for c in raw_contours]))
            for i, c in enumerate(raw_contours):
                if i != raw_max_idx and raw_hierarchy[0][i][3] == raw_max_idx and cv2.contourArea(c) > 20:
                    cv2.drawContours(self.inner_obstacle_mask, [c], -1, 255, thickness=-1)

        if np.count_nonzero(self.inner_obstacle_mask) > 0:
            obstacle_free = (self.inner_obstacle_mask == 0).astype(np.uint8)
            self.inner_obstacle_clearance_m = cv2.distanceTransform(obstacle_free, cv2.DIST_L2, 5) * float(res)
        else:
            self.inner_obstacle_clearance_m = None

        # 用“腐蚀后的自由空间”生成 Fields2Cover 几何边界，相当于先把墙/障碍物膨胀，
        # 再规划覆盖线。这样生成的 swath 本身就不会贴在 Nav2 膨胀层上。
        coverage_binary = binary.copy()
        erosion_px = int(round(self.coverage_cell_erosion_m / float(res))) if float(res) > 0 else 0
        if erosion_px > 0:
            kernel_size = 2 * erosion_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            eroded = cv2.erode(binary, kernel, iterations=1)
            if np.count_nonzero(eroded) > 100:
                coverage_binary = eroded
                self.get_logger().info(f'覆盖区域已向内腐蚀 {self.coverage_cell_erosion_m:.2f}m，用于避开墙边/障碍膨胀层。')
            else:
                self.get_logger().warn('coverage_cell_erosion_m 过大导致可覆盖区域几乎为空，已退回未腐蚀地图。')

        keepout_px = int(round(self.coverage_inner_obstacle_keepout_m / float(res))) if float(res) > 0 else 0
        if keepout_px > 0 and np.count_nonzero(self.inner_obstacle_mask) > 0:
            kernel_size = 2 * keepout_px + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            inner_keepout = cv2.dilate(self.inner_obstacle_mask, kernel, iterations=1)
            coverage_binary[inner_keepout > 0] = 0
            self.get_logger().info(
                f'内部障碍物额外保留 {self.coverage_inner_obstacle_keepout_m:.2f}m 安全圈，用于减少障碍物旁碎片路径。'
            )

        # V33：新场地里地图外部经常也被标成白色自由区，必须只保留主覆盖连通区域。
        coverage_binary = self.select_main_coverage_component(coverage_binary)

        contours, hierarchy = cv2.findContours(coverage_binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise RuntimeError('地图中没有找到可用轮廓')
        max_idx = int(np.argmax([cv2.contourArea(c) for c in contours]))
        cell = f2c.Cell()

        def add_ring(contour, is_outer):
            epsilon = (0.02 if is_outer else 0.005) * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) < 3:
                return

            pts = []
            for pt in approx:
                px, py = pt[0][0], pt[0][1]
                pts.append((origin[0] + (px * res), origin[1] + ((h - py) * res)))

            area = sum(
                pts[i][0] * pts[(i + 1) % len(pts)][1]
                - pts[(i + 1) % len(pts)][0] * pts[i][1]
                for i in range(len(pts))
            )
            if (area > 0) != is_outer:
                pts.reverse()

            ring = f2c.LinearRing()
            for wx, wy in pts:
                ring.addPoint(wx, wy)
            ring.addPoint(pts[0][0], pts[0][1])
            cell.addRing(ring)

        add_ring(contours[max_idx], True)
        if hierarchy is not None:
            for i, c in enumerate(contours):
                if i != max_idx and hierarchy[0][i][3] == max_idx and cv2.contourArea(c) > 20:
                    add_ring(c, False)
        return cell

    def world_to_map_pixel(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        if self.map_resolution is None or self.map_origin is None or self.map_height is None or self.map_width is None:
            return None
        px = int(round((x - self.map_origin[0]) / self.map_resolution))
        py = int(round(self.map_height - ((y - self.map_origin[1]) / self.map_resolution)))
        if px < 0 or px >= self.map_width or py < 0 or py >= self.map_height:
            return None
        return px, py

    def map_pixel_to_world(self, px: int, py: int) -> Tuple[float, float]:
        wx = self.map_origin[0] + px * self.map_resolution
        wy = self.map_origin[1] + (self.map_height - py) * self.map_resolution
        return float(wx), float(wy)

    def clearance_at_world(self, x: float, y: float) -> float:
        if self.clearance_map_m is None:
            return 999.0
        pix = self.world_to_map_pixel(x, y)
        if pix is None:
            return 0.0
        px, py = pix
        return float(self.clearance_map_m[py, px])

    def project_to_safe_goal(self, x: float, y: float) -> Optional[Tuple[float, float, float]]:
        """把贴墙/贴障碍的覆盖端点投影到最近的安全自由点。

        返回 (safe_x, safe_y, clearance_m)。若附近找不到满足 clearance 的点，返回 None。
        """
        if not self.coverage_use_safe_goal_projection or self.clearance_map_m is None:
            return x, y, self.clearance_at_world(x, y)

        current_clearance = self.clearance_at_world(x, y)
        if current_clearance >= self.coverage_min_clearance_m:
            return x, y, current_clearance

        center = self.world_to_map_pixel(x, y)
        if center is None:
            return None
        cx, cy = center
        r_px = max(1, int(math.ceil(self.coverage_safe_projection_radius_m / self.map_resolution)))
        x0, x1 = max(0, cx - r_px), min(self.map_width, cx + r_px + 1)
        y0, y1 = max(0, cy - r_px), min(self.map_height, cy + r_px + 1)
        crop = self.clearance_map_m[y0:y1, x0:x1]
        safe_mask = crop >= self.coverage_min_clearance_m
        if not np.any(safe_mask):
            return None

        yy, xx = np.nonzero(safe_mask)
        abs_x = xx + x0
        abs_y = yy + y0
        # 优先选离原始端点最近的安全点；距离相同时偏向 clearance 更大的点。
        d2 = (abs_x - cx) ** 2 + (abs_y - cy) ** 2
        score = d2 - (crop[yy, xx] / max(self.map_resolution, 1e-6)) * 0.01
        best_i = int(np.argmin(score))
        safe_x, safe_y = self.map_pixel_to_world(int(abs_x[best_i]), int(abs_y[best_i]))
        return safe_x, safe_y, float(self.clearance_map_m[int(abs_y[best_i]), int(abs_x[best_i])])

    def inner_obstacle_clearance_at_world(self, x: float, y: float) -> float:
        if self.inner_obstacle_clearance_m is None:
            return 999.0
        pix = self.world_to_map_pixel(x, y)
        if pix is None:
            return 0.0
        px, py = pix
        return float(self.inner_obstacle_clearance_m[py, px])

    def min_inner_obstacle_clearance_on_segment(self, sx: float, sy: float, ex: float, ey: float) -> float:
        if self.inner_obstacle_clearance_m is None:
            return 999.0
        length = math.hypot(ex - sx, ey - sy)
        if length <= 1e-6:
            return self.inner_obstacle_clearance_at_world(sx, sy)
        n = max(2, int(math.ceil(length / self.coverage_swath_sample_step_m)) + 1)
        min_clearance = 999.0
        for k in range(n):
            t = k / (n - 1)
            x = sx + (ex - sx) * t
            y = sy + (ey - sy) * t
            min_clearance = min(min_clearance, self.inner_obstacle_clearance_at_world(x, y))
        return min_clearance

    def min_clearance_on_segment(self, sx: float, sy: float, ex: float, ey: float) -> float:
        """采样检查一条覆盖线在整段上离任意障碍/未知区的最小距离。"""
        if self.clearance_map_m is None:
            return 999.0
        length = math.hypot(ex - sx, ey - sy)
        if length <= 1e-6:
            return self.clearance_at_world(sx, sy)
        n = max(2, int(math.ceil(length / self.coverage_swath_sample_step_m)) + 1)
        min_clearance = 999.0
        for k in range(n):
            t = k / (n - 1)
            x = sx + (ex - sx) * t
            y = sy + (ey - sy) * t
            min_clearance = min(min_clearance, self.clearance_at_world(x, y))
        return min_clearance

    def make_coverage_pose(self, x: float, y: float, yaw: float) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = self.map_frame
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        qz, qw = yaw_to_quat(yaw)
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return pose

    def generate_and_preview_path(self):
        if self.coverage_use_grid_planner:
            if self.generate_grid_coverage_path():
                return
            self.get_logger().warn('V34安全栅格规划失败，尝试回退 Fields2Cover。若地图轮廓自交，回退模式仍可能失败。')

        robot = f2c.Robot()
        robot.robot_width = self.coverage_robot_width
        robot.op_width = self.coverage_op_width
        robot.min_radius = 0.01
        robot.max_vel = 0.2

        self.get_logger().info('提取地图几何边界并生成覆盖航点...')
        try:
            cell = self.get_clean_cell_from_map(self.map_yaml, self.map_pgm)
        except Exception as e:
            self.get_logger().error(f'地图解析异常: {e}')
            return

        sg = f2c.SG_BruteForce()
        try:
            obj_func = f2c.OBJ_SwathLength()
            opt_angle = sg.computeBestAngle(obj_func, robot.op_width, cell)
        except Exception:
            opt_angle = 0.0

        swaths = sg.generateSwaths(opt_angle, robot.op_width, cell)
        sorted_swaths = f2c.RP_Boustrophedon().genSortedSwaths(swaths)

        self.waypoints.clear()
        rviz_path = Path()
        rviz_path.header.frame_id = self.map_frame
        rviz_path.header.stamp = self.get_clock().now().to_msg()

        skipped_short = 0
        skipped_near_obstacle_fragments = 0
        skipped_swath_clearance = 0
        projected_goals = 0
        skipped_unsafe = 0
        trim_m = self.coverage_endpoint_trim_m

        for i in range(sorted_swaths.size()):
            swath = sorted_swaths.at(i)
            line = swath.getPath()
            p_start = line.startPoint()
            p_end = line.endPoint()

            sx, sy = float(p_start.getX()), float(p_start.getY())
            ex, ey = float(p_end.getX()), float(p_end.getY())
            dx, dy = ex - sx, ey - sy
            length = math.hypot(dx, dy)
            if length < max(0.05, self.coverage_min_swath_length_m):
                skipped_short += 1
                continue

            # v4：Fields2Cover 遇到内部障碍物时会产生很多短碎片线段，
            # Nav2 在这些线段之间切换时容易表现成“绕圈”。
            # 因此跳过贴近内部障碍物的短 swath，只保留主要长覆盖线。
            if self.coverage_skip_near_obstacle_fragments:
                min_inner_clearance = self.min_inner_obstacle_clearance_on_segment(sx, sy, ex, ey)
                if (
                    length <= self.coverage_near_obstacle_max_swath_length_m
                    and min_inner_clearance < self.coverage_near_obstacle_min_clearance_m
                ):
                    skipped_near_obstacle_fragments += 1
                    continue

            ux, uy = dx / length, dy / length
            local_trim = min(trim_m, max(0.0, (length - self.coverage_min_swath_length_m) * 0.5))
            sx_t, sy_t = sx + ux * local_trim, sy + uy * local_trim
            ex_t, ey_t = ex - ux * local_trim, ey - uy * local_trim

            # V33：只验证端点不够，新场地里 Fields2Cover 可能生成穿过障碍物的 swath。
            # 这里对整条修剪后的线段采样，任意点 clearance 不足就整条丢弃。
            if self.coverage_validate_swath_clearance:
                min_swath_clearance = self.min_clearance_on_segment(sx_t, sy_t, ex_t, ey_t)
                if min_swath_clearance < self.coverage_swath_min_clearance_m:
                    skipped_swath_clearance += 1
                    continue

            yaw = math.atan2(ey - sy, ex - sx)

            safe_points = []
            for raw_x, raw_y in [(sx_t, sy_t), (ex_t, ey_t)]:
                before_clearance = self.clearance_at_world(raw_x, raw_y)
                projected = self.project_to_safe_goal(raw_x, raw_y)
                if projected is None:
                    skipped_unsafe += 1
                    if self.coverage_skip_unsafe_waypoints:
                        safe_points.append(None)
                        continue
                    safe_points.append((raw_x, raw_y))
                    continue
                safe_x, safe_y, after_clearance = projected
                if math.hypot(safe_x - raw_x, safe_y - raw_y) > 1e-3 or after_clearance > before_clearance + 1e-3:
                    projected_goals += 1
                safe_points.append((safe_x, safe_y))

            if any(p is None for p in safe_points):
                continue

            pose_start = self.make_coverage_pose(safe_points[0][0], safe_points[0][1], yaw)
            pose_end = self.make_coverage_pose(safe_points[1][0], safe_points[1][1], yaw)

            # 避免连续重复点让 Nav2 反复处理零距离目标。
            for pose in [pose_start, pose_end]:
                if self.waypoints:
                    last = self.waypoints[-1].pose.position
                    if math.hypot(pose.pose.position.x - last.x, pose.pose.position.y - last.y) < 0.05:
                        continue
                self.waypoints.append(pose)
                rviz_path.poses.append(pose)

        self.path_pub.publish(rviz_path)
        self.path_pub_timer = self.create_timer(2.0, lambda: self.path_pub.publish(rviz_path))
        self.get_logger().info(
            f'覆盖航点生成完毕，共 {len(self.waypoints)} 个端点；'
            f'地图腐蚀 {self.coverage_cell_erosion_m:.2f}m，端点内缩 {trim_m:.2f}m，安全 clearance≥{self.coverage_min_clearance_m:.2f}m；'
            f'投影 {projected_goals} 个，跳过短 swath {skipped_short} 条，'
            f'跳过障碍物旁碎片 swath {skipped_near_obstacle_fragments} 条，'
            f'跳过穿障碍/clearance不足 swath {skipped_swath_clearance} 条，跳过不安全端点 {skipped_unsafe} 个。'
        )
        self.speak_event('route_ready', repeat_cooldown_sec=30.0)

    # =========================
    # Nav2 调度
    # =========================
    def send_next_coverage_goal(self):
        if self.task_state != TASK_COVERAGE_NAV:
            return
        if self.current_wp_idx >= len(self.waypoints):
            self.task_state = TASK_DONE
            self.get_logger().info('全图覆盖任务结束。')
            self.speak_event('end_cleaning', repeat_cooldown_sec=30.0)
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = self.waypoints[self.current_wp_idx]
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()

        x = goal_msg.pose.pose.position.x
        y = goal_msg.pose.pose.position.y
        self.nav_mode = NAV_MODE_COVERAGE
        self.get_logger().info(f'覆盖导航 [{self.current_wp_idx + 1}/{len(self.waypoints)}] -> X={x:.2f}, Y={y:.2f}')

        future = self.nav_client.send_goal_async(goal_msg)
        future.add_done_callback(lambda f: self.nav_goal_response_callback(f, NAV_MODE_COVERAGE))

    def make_pose(self, x: float, y: float, yaw: float) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = self.map_frame
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        qz, qw = yaw_to_quat(yaw)
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return pose

    def get_target_category(self, cls_name: Optional[str]) -> str:
        """根据 YOLO 类别名返回分类：bottle / can / unknown。"""
        if cls_name in self.CAN_CLASSES:
            return 'can'
        if cls_name in self.BOTTLE_CLASSES:
            return 'bottle'
        return 'unknown'

    def category_display_name(self, cls_name: Optional[str]) -> str:
        """把内部分类名转换成中文，专门用于终端打印。"""
        category = self.get_target_category(cls_name)
        if category == 'can':
            return '易拉罐'
        if category == 'bottle':
            return '饮料瓶'
        return '未知分类'

    def category_short_name(self, cls_name: Optional[str]) -> str:
        """OpenCV 调试图上尽量使用 ASCII，避免中文显示异常。"""
        category = self.get_target_category(cls_name)
        if category == 'can':
            return 'can'
        if category == 'bottle':
            return 'bottle'
        return 'unknown'

    def target_display_name(self, cls_name: Optional[str]) -> str:
        if not cls_name:
            return '未知目标'
        return self.TARGET_DISPLAY_NAMES.get(cls_name, str(cls_name))

    def log_detection_info(
        self,
        stage: str,
        cls_name: Optional[str],
        conf: Optional[float] = None,
        tx: Optional[float] = None,
        ty: Optional[float] = None,
        extra: str = '',
        throttle_sec: Optional[float] = None,
    ):
        """打印目标类别和饮料瓶/易拉罐分类信息。

        相机回调频率较高，因此默认按 stage+类别 节流，避免终端刷屏。
        重要事件可传 throttle_sec=0.0 强制打印。
        """
        if cls_name is None:
            cls_name = 'None'
        if throttle_sec is None:
            throttle_sec = self.detection_log_interval_sec

        key = (stage, str(cls_name))
        now = time.time()
        if throttle_sec > 0.0:
            last = self._last_detection_log_time.get(key, 0.0)
            if now - last < throttle_sec:
                return
        self._last_detection_log_time[key] = now

        category_name = self.category_display_name(cls_name)
        target_name = self.target_display_name(cls_name)
        parts = [f'{stage}: 目标类型={cls_name}({target_name})', f'分类={category_name}']
        if conf is not None:
            parts.append(f'置信度={conf:.2f}')
        if tx is not None and ty is not None:
            parts.append(f'中心=({tx:.0f},{ty:.0f})')
        if extra:
            parts.append(extra)
        self.get_logger().info('，'.join(parts))

    def get_dropoff_pose_for_current_target(self) -> PoseStamped:
        """根据当前夹取目标分类返回对应投放点；未知类别默认按饮料瓶处理。"""
        if self.current_carry_category == 'can':
            return self.make_pose(self.can_dropoff_x, self.can_dropoff_y, self.can_dropoff_yaw)
        return self.make_pose(self.dropoff_x, self.dropoff_y, self.dropoff_yaw)

    def send_single_nav_goal(self, pose: PoseStamped, mode: str):
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        self.nav_mode = mode
        future = self.nav_client.send_goal_async(goal_msg)
        future.add_done_callback(lambda f: self.nav_goal_response_callback(f, mode))

    def nav_goal_response_callback(self, future, mode: str):
        try:
            goal_handle = future.result()
        except Exception as e:
            self.get_logger().error(f'Nav2 goal response 异常: {e}')
            self.handle_nav_failure(mode)
            return

        # 新目标才更新 goal_handle；旧的异步回调不应覆盖当前 handle
        if mode == self.nav_mode:
            self.goal_handle = goal_handle

        if not goal_handle.accepted:
            self.get_logger().warn(f'Nav2 拒绝目标，mode={mode}')
            self.handle_nav_failure(mode)
            return

        goal_handle.get_result_async().add_done_callback(lambda f: self.nav_result_callback(f, mode))

    def nav_result_callback(self, future, mode: str):
        # 旧的覆盖目标被取消后，可能仍然会回来一个 result；若当前 mode/state 已变化，忽略。
        if mode != self.nav_mode:
            return

        try:
            _ = future.result()
        except Exception as e:
            self.get_logger().warn(f'Nav2 result 异常，mode={mode}: {e}')

        if mode == NAV_MODE_COVERAGE:
            if self.task_state != TASK_COVERAGE_NAV:
                return
            self.current_wp_idx += 1
            self.send_next_coverage_goal()

        elif mode == NAV_MODE_DROPOFF:
            if self.task_state != TASK_NAV_TO_DROPOFF:
                return
            self.get_logger().info('已到达投放点，开始放置瓶子。')
            self.execute_dropoff_pipeline()

        elif mode == NAV_MODE_RETURN:
            if self.task_state != TASK_RETURN_BREAKPOINT:
                return
            self.get_logger().info('已返回打断点，继续原覆盖任务。')
            self.breakpoint_pose = None
            self.reset_vision_tracking()
            self.trigger_cooldown_until = time.time() + self.trigger_cooldown_sec
            self.task_state = TASK_COVERAGE_NAV
            self.nav_mode = NAV_MODE_COVERAGE
            self.send_next_coverage_goal()

    def handle_nav_failure(self, mode: str):
        if mode == NAV_MODE_COVERAGE:
            if self.task_state == TASK_COVERAGE_NAV:
                self.current_wp_idx += 1
                self.send_next_coverage_goal()
        elif mode == NAV_MODE_DROPOFF:
            self.get_logger().error('投放点导航失败。为了避免一直夹着瓶子，停止任务并保持夹爪闭合。')
            self.task_state = TASK_DONE
            self.drive_chassis(0, 0, 0)
        elif mode == NAV_MODE_RETURN:
            self.get_logger().warn('返回断点失败，将直接继续当前覆盖航点。')
            self.breakpoint_pose = None
            self.task_state = TASK_COVERAGE_NAV
            self.send_next_coverage_goal()

    def cancel_current_nav_and_then(self, after_cancel_cb):
        self.drive_chassis(0, 0, 0)
        if self.goal_handle is None:
            after_cancel_cb()
            return
        try:
            cancel_future = self.goal_handle.cancel_goal_async()
            cancel_future.add_done_callback(lambda _: after_cancel_cb())
        except Exception as e:
            self.get_logger().warn(f'取消 Nav2 目标失败或目标已结束: {e}')
            after_cancel_cb()

    def get_robot_pose_in_map(self) -> Optional[PoseStamped]:
        if self.tf_buffer is None:
            return None
        try:
            trans = self.tf_buffer.lookup_transform(
                self.map_frame,
                self.robot_base_frame,
                Time(),
                timeout=Duration(seconds=0.2),
            )
        except TransformException as e:
            self.get_logger().warn(f'读取 TF {self.map_frame}->{self.robot_base_frame} 失败: {e}')
            return None

        pose = PoseStamped()
        pose.header.frame_id = self.map_frame
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = trans.transform.translation.x
        pose.pose.position.y = trans.transform.translation.y
        pose.pose.position.z = trans.transform.translation.z
        pose.pose.orientation = trans.transform.rotation
        return pose

    def fallback_breakpoint_pose(self) -> Optional[PoseStamped]:
        # TF 失败时，至少回到“当前还没完成的覆盖目标点”。
        if 0 <= self.current_wp_idx < len(self.waypoints):
            return self.waypoints[self.current_wp_idx]
        return None

    # =========================
    # 发现阶段防误检工具
    # =========================
    def detection_trigger_allowed(self) -> bool:
        return time.time() >= self.trigger_cooldown_until

    def reset_lie_confirmation(self):
        self.lie_confirm_count = 0
        self.lie_pending_cls = None
        self.lie_pending_tx = None
        self.lie_pending_ty = None
        self.lie_miss_count = 0
        self.lie_candidate_brake_count = 0

    def hold_lie_confirmation_on_miss(self) -> bool:
        """候选躺瓶短暂丢帧时保持确认进度，避免 1/2、2/3 后被单帧丢失清零。"""
        if self.lie_confirm_count <= 0 or self.lie_pending_tx is None:
            self.reset_lie_confirmation()
            return False
        self.lie_miss_count += 1
        if self.lie_miss_count <= self.lying_confirm_miss_tolerance_frames:
            return True
        self.reset_lie_confirmation()
        return False

    def brake_for_lie_candidate(self):
        """覆盖导航时看到疑似躺瓶，短暂停车给内置相机多看几帧。"""
        if (
            self.task_state == TASK_COVERAGE_NAV
            and self.coverage_brake_on_lie_candidate
            and self.lie_candidate_brake_count < self.lie_candidate_brake_frames
        ):
            self.drive_chassis(0, 0, 0)
            self.lie_candidate_brake_count += 1

    def reset_vertical_confirmation(self):
        self.vertical_confirm_count = 0
        self.vertical_pending_cls = None
        self.vertical_pending_tx = None
        self.vertical_pending_ty = None

    def reset_discovery_confirmation(self):
        self.reset_lie_confirmation()
        self.reset_vertical_confirmation()

    def box_passes_discovery_filters(self, box, x1: int, y1: int, x2: int, y2: int, img_shape) -> Tuple[bool, float]:
        # 置信度过滤：减少偶发低置信度误识别。
        conf = 1.0
        try:
            if getattr(box, 'conf', None) is not None:
                conf = float(box.conf[0])
        except Exception:
            conf = 1.0
        if conf < self.min_detection_conf:
            return False, conf

        # 面积过滤：极小框大概率是远处杂物/噪声。
        h, w = img_shape[:2]
        img_area = max(1, h * w)
        box_area_ratio = max(0, x2 - x1) * max(0, y2 - y1) / img_area
        if box_area_ratio < self.min_box_area_ratio:
            return False, conf

        return True, conf

    def box_geometry_metrics(self, x1: int, y1: int, x2: int, y2: int, img_shape):
        h, w = img_shape[:2]
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)
        img_area = max(1, h * w)
        area_ratio = (box_w * box_h) / float(img_area)
        elongation = max(box_w / float(box_h), box_h / float(box_w))
        tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
        center_x_norm = abs(tx - (w // 2)) / float(max(1, w // 2))
        center_y_norm = ty / float(max(1, h))
        return box_w, box_h, area_ratio, elongation, tx, ty, center_x_norm, center_y_norm

    def is_expected_post_collapse_class(self, cls_name: Optional[str]) -> bool:
        return (
            bool(cls_name)
            and self.task_state in [TASK_SEEK_LYING, TASK_ALIGN_GRAB]
            and self.grab_from_collapse
            and self.expected_lie_cls_after_collapse is not None
            and cls_name == self.expected_lie_cls_after_collapse
        )

    def should_force_lie_filter(self, cls_name: Optional[str]) -> bool:
        return (
            cls_name in self.FORCE_LYING_CLASSES
            or (self.post_collapse_force_expected_class and self.is_expected_post_collapse_class(cls_name))
        )

    def seek_uses_normal_lie_logic(self) -> bool:
        return self.task_state == TASK_SEEK_LYING and self.post_collapse_use_normal_lie_logic

    def get_current_lie_required_frames(self) -> int:
        if self.seek_uses_normal_lie_logic():
            return self.lying_discovery_confirm_frames
        return self.lying_seek_confirm_frames if self.task_state == TASK_SEEK_LYING else self.lying_discovery_confirm_frames

    def get_current_lie_stable_px(self) -> float:
        if self.seek_uses_normal_lie_logic():
            return self.lying_stable_px
        return self.lying_seek_stable_px if self.task_state == TASK_SEEK_LYING else self.lying_stable_px

    def box_passes_lie_discovery_filters(self, box, x1: int, y1: int, x2: int, y2: int, img_shape, use_seek_thresholds: bool = False, cls_name: Optional[str] = None) -> Tuple[bool, float, str]:
        """内置相机躺瓶发现阶段专用过滤。

        误检最危险的时刻是覆盖导航中：一旦误触发就会取消 Nav2，进入视觉 PID，
        于是小车可能原地旋转。这里比通用 detection filters 更严格。
        """
        conf = 1.0
        try:
            if getattr(box, 'conf', None) is not None:
                conf = float(box.conf[0])
        except Exception:
            conf = 1.0
        if self.should_force_lie_filter(cls_name):
            min_conf = self.force_lying_min_detection_conf
            min_area = self.force_lying_min_box_area_ratio
            min_elong = self.force_lying_min_elongation_ratio
            center_x_margin = self.force_lying_center_x_margin_ratio
            min_center_y = 0.0
            mode = 'force_lying'
        elif use_seek_thresholds:
            min_conf = self.lying_seek_min_detection_conf
            min_area = self.lying_seek_min_box_area_ratio
            min_elong = self.lying_seek_min_elongation_ratio
            center_x_margin = self.lying_seek_center_x_margin_ratio
            min_center_y = self.lying_seek_min_center_y_ratio
            mode = 'seek'
        else:
            min_conf = self.lying_min_detection_conf
            min_area = self.lying_min_box_area_ratio
            min_elong = self.lying_min_elongation_ratio
            center_x_margin = self.lying_center_x_margin_ratio
            min_center_y = self.lying_min_center_y_ratio
            mode = 'coverage'

        if conf < min_conf:
            return False, conf, f'{mode} conf {conf:.2f} < {min_conf:.2f}'

        _, _, area_ratio, elongation, _, _, center_x_norm, center_y_norm = self.box_geometry_metrics(
            x1, y1, x2, y2, img_shape
        )
        if area_ratio < min_area:
            return False, conf, f'{mode} area {area_ratio:.4f} < {min_area:.4f}'
        if self.lying_max_box_area_ratio > 0 and area_ratio > self.lying_max_box_area_ratio:
            return False, conf, f'{mode} area {area_ratio:.2f} > {self.lying_max_box_area_ratio:.2f}'
        if elongation < min_elong:
            return False, conf, f'{mode} elongation {elongation:.2f} < {min_elong:.2f}'
        if center_x_norm > center_x_margin:
            return False, conf, f'{mode} center_x {center_x_norm:.2f} > {center_x_margin:.2f}'
        if center_y_norm < min_center_y:
            return False, conf, f'{mode} center_y {center_y_norm:.2f} < {min_center_y:.2f}'
        return True, conf, f'{mode} conf={conf:.2f} area={area_ratio:.3f} elong={elongation:.2f}'

    def box_passes_lie_tracking_filters(self, box, x1: int, y1: int, x2: int, y2: int, img_shape, cls_name: Optional[str] = None) -> bool:
        """进入对准后仍保留轻量过滤，防止锁定误检后一直追踪地面纹理。

        v12: 撞倒后的预期类别，以及 force_lying 类别，用更接近“原本躺瓶”的宽松门槛，
        否则一两帧框形变化就会从 ALIGN_GRAB 掉回失败。
        """
        conf = 1.0
        try:
            if getattr(box, 'conf', None) is not None:
                conf = float(box.conf[0])
        except Exception:
            conf = 1.0

        if self.should_force_lie_filter(cls_name):
            min_conf = min(self.track_min_detection_conf, self.force_lying_min_detection_conf)
            min_area = min(self.track_min_box_area_ratio, self.force_lying_min_box_area_ratio)
            min_elong = min(self.track_min_elongation_ratio, self.force_lying_min_elongation_ratio)
        else:
            min_conf = self.track_min_detection_conf
            min_area = self.track_min_box_area_ratio
            min_elong = self.track_min_elongation_ratio

        if conf < min_conf:
            return False
        _, _, area_ratio, elongation, _, _, _, _ = self.box_geometry_metrics(x1, y1, x2, y2, img_shape)
        if area_ratio < min_area:
            return False
        if elongation < min_elong:
            return False
        return True

    def box_passes_vertical_shape_filter(self, x1: int, y1: int, x2: int, y2: int, img_shape) -> Tuple[bool, str]:
        """外置相机专用：只允许“看起来是竖着”的检测框触发撞倒流程。

        这个过滤只用于覆盖导航中的竖瓶发现阶段，不用于后续对准跟踪，
        避免机器人靠近后画面变化导致目标丢失。
        """
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)
        aspect = box_h / float(box_w)
        if aspect < self.vertical_min_aspect_ratio:
            return False, f'aspect h/w={aspect:.2f} < {self.vertical_min_aspect_ratio:.2f}'

        h, w = img_shape[:2]
        area_ratio = (box_w * box_h) / float(max(1, h * w))
        if self.vertical_max_area_ratio > 0 and area_ratio > self.vertical_max_area_ratio:
            return False, f'area={area_ratio:.2f} > {self.vertical_max_area_ratio:.2f}'

        return True, f'aspect h/w={aspect:.2f}'

    def update_lie_confirmation(self, cls_name: str, tx: int, ty: int, required_frames: Optional[int] = None, stable_px: Optional[float] = None) -> bool:
        frame_gate = max(1, required_frames or self.lying_discovery_confirm_frames)
        base_gate_px = stable_px if stable_px is not None else self.lying_stable_px
        # 已有候选后允许更大的重捕获范围：小车还在动、YOLO 框会跳，60px 之类的门槛太容易清零。
        gate_px = self.lying_reacquire_px if self.lie_confirm_count > 0 else base_gate_px
        same_class = self.lying_class_agnostic_confirmation or self.lie_pending_cls == cls_name
        same_target = (
            same_class
            and self.lie_pending_tx is not None
            and math.hypot(tx - self.lie_pending_tx, ty - self.lie_pending_ty) <= gate_px
        )
        if same_target:
            self.lie_confirm_count += 1
            self.lie_pending_cls = cls_name
            self.lie_pending_tx = 0.65 * self.lie_pending_tx + 0.35 * tx
            self.lie_pending_ty = 0.65 * self.lie_pending_ty + 0.35 * ty
            self.lie_miss_count = 0
        else:
            self.lie_confirm_count = 1
            self.lie_pending_cls = cls_name
            self.lie_pending_tx = tx
            self.lie_pending_ty = ty
            self.lie_miss_count = 0
        return self.lie_confirm_count >= frame_gate

    def update_vertical_confirmation(self, cls_name: str, tx: int, ty: int) -> bool:
        same_target = (
            self.vertical_pending_cls == cls_name
            and self.vertical_pending_tx is not None
            and math.hypot(tx - self.vertical_pending_tx, ty - self.vertical_pending_ty) <= self.discovery_stable_px
        )
        if same_target:
            self.vertical_confirm_count += 1
            self.vertical_pending_tx = 0.5 * self.vertical_pending_tx + 0.5 * tx
            self.vertical_pending_ty = 0.5 * self.vertical_pending_ty + 0.5 * ty
        else:
            self.vertical_confirm_count = 1
            self.vertical_pending_cls = cls_name
            self.vertical_pending_tx = tx
            self.vertical_pending_ty = ty
        return self.vertical_confirm_count >= self.discovery_confirm_frames

    # =========================
    # 视觉打断入口
    # =========================
    def reset_vision_tracking(self, preserve_collapse_context: bool = False):
        keep_expected_cls = self.expected_lie_cls_after_collapse if preserve_collapse_context else None
        keep_locked_collapse_cls = self.locked_collapse_cls if preserve_collapse_context else None
        keep_grab_from_collapse = self.grab_from_collapse if preserve_collapse_context else False
        keep_reseek_count = self.post_collapse_reseek_count if preserve_collapse_context else 0

        self.locked_grab_cls = None
        self.locked_collapse_cls = None
        # v12：竖瓶撞倒后，保留“刚才被撞倒的类别”，让内置相机重捕获时优先找它。
        self.expected_lie_cls_after_collapse = None
        self.grab_from_collapse = False
        self.post_collapse_reseek_count = 0
        self.anchor_tx, self.anchor_ty = None, None
        self.smooth_tx, self.smooth_ty, self.smooth_angle = None, None, None
        self.current_grab_arm_x = self.grab_arm_x
        self.current_grab_err_y = None
        self.collapse_smooth_tx = None
        self.collapse_align_start_time = None
        self.aligned_grab_count = 0
        self.aligned_collapse_count = 0
        self.lost_patience = 0
        self.seek_lost_frames = 0
        self.z_locked = False
        self.grab_align_start_time = None
        self.grab_tracking_miss_count = 0
        self.grab_aligned_miss_count = 0
        self.reset_discovery_confirmation()
        self.expected_lie_cls_after_collapse = keep_expected_cls
        self.locked_collapse_cls = keep_locked_collapse_cls
        self.grab_from_collapse = keep_grab_from_collapse
        self.post_collapse_reseek_count = keep_reseek_count
        self.pid_x_grab.reset()
        self.pid_y_grab.reset()
        self.pid_z_grab.reset()
        self.pid_yaw_collapse.reset()

    def begin_interrupt_for_lie_bottle(self):
        if self.task_state != TASK_COVERAGE_NAV:
            return
        self.task_state = TASK_INTERRUPTING
        self.expected_lie_cls_after_collapse = None
        self.grab_from_collapse = False
        self.post_collapse_reseek_count = 0
        self.breakpoint_pose = self.get_robot_pose_in_map() or self.fallback_breakpoint_pose()
        self.get_logger().info(
            f'检测到躺瓶：目标类型={self.locked_grab_cls}({self.target_display_name(self.locked_grab_cls)})，分类={self.category_display_name(self.locked_grab_cls)}，暂停覆盖导航，准备对准夹取。'
        )

        def after_cancel():
            self.action_in_progress = False
            self.grab_align_start_time = time.time()
            self.task_state = TASK_ALIGN_GRAB
            self.speak_detected_target(self.locked_grab_cls, repeat_cooldown_sec=8.0)
            self.get_logger().info(
                f'覆盖导航已暂停，进入躺瓶对准：目标类型={self.locked_grab_cls}({self.target_display_name(self.locked_grab_cls)})，分类={self.category_display_name(self.locked_grab_cls)}。'
            )

        self.action_in_progress = True
        self.cancel_current_nav_and_then(after_cancel)

    def begin_interrupt_for_vertical_bottle(self):
        if self.task_state != TASK_COVERAGE_NAV:
            return
        self.task_state = TASK_INTERRUPTING
        self.expected_lie_cls_after_collapse = None
        self.grab_from_collapse = False
        self.post_collapse_reseek_count = 0
        self.breakpoint_pose = self.get_robot_pose_in_map() or self.fallback_breakpoint_pose()
        self.get_logger().info(
            f'检测到竖瓶：目标类型={self.locked_collapse_cls}({self.target_display_name(self.locked_collapse_cls)})，分类={self.category_display_name(self.locked_collapse_cls)}，暂停覆盖导航，准备撞倒。'
        )

        def after_cancel():
            # 先闭合爪子，保持你原 1.py 的撞击前准备动作
            self.send_gripper_goal(2, 0.5)
            self.speak_detected_target(self.locked_collapse_cls, repeat_cooldown_sec=8.0)
            self.get_logger().info(
                f'覆盖导航已暂停，闭合爪子后进入竖瓶对准：目标类型={self.locked_collapse_cls}({self.target_display_name(self.locked_collapse_cls)})，分类={self.category_display_name(self.locked_collapse_cls)}。'
            )
            self._timer_prep_collapse = self.create_timer(0.5, self._start_align_collapse)

        self.action_in_progress = True
        self.cancel_current_nav_and_then(after_cancel)

    # =========================
    # 内置相机：躺瓶检测 / 对准 / 夹取
    # =========================
    def internal_cam_cb(self, msg: Image):
        if self.action_in_progress or self.is_inferencing:
            return
        if self.task_state not in [TASK_COVERAGE_NAV, TASK_SEEK_LYING, TASK_ALIGN_GRAB]:
            return

        self.is_inferencing = True
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            h, w, _ = img.shape
            aim_x = w // 2

            if self.task_state in [TASK_COVERAGE_NAV, TASK_SEEK_LYING]:
                # 重要：覆盖导航中没有发现瓶子时，不能 publish 零速度，否则会抢 Nav2 的 cmd_vel。
                found = self.detect_lie_bottle_in_frame(img, aim_x)
                if found:
                    if self.task_state == TASK_COVERAGE_NAV:
                        self.begin_interrupt_for_lie_bottle()
                    else:
                        self.grab_from_collapse = True
                        self.grab_align_start_time = time.time()
                        self.task_state = TASK_ALIGN_GRAB
                        self.speak_detected_target(self.locked_grab_cls, repeat_cooldown_sec=8.0)
                        self.get_logger().info(
                            f'竖瓶已倒地，内置相机按普通躺瓶逻辑锁定，进入夹取对准：目标类型={self.locked_grab_cls}({self.target_display_name(self.locked_grab_cls)})，分类={self.category_display_name(self.locked_grab_cls)}。'
                        )
                else:
                    if self.task_state == TASK_SEEK_LYING:
                        self.seek_lost_frames += 1
                        if self.seek_lost_frames > self.MAX_SEEK_LYING_FRAMES:
                            self.get_logger().warn('撞倒后长时间未找到躺瓶，放弃本次处理并返回断点继续覆盖。')
                            self.resume_after_failed_handling()
                    cv2.putText(img, 'COVERAGE/SEEK: scanning bottle', (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            elif self.task_state == TASK_ALIGN_GRAB:
                self.align_grab_with_internal_camera(img, aim_x, h)

            if self.show_debug_image:
                cv2.imshow('Internal Tracking View', img)
                cv2.waitKey(1)
        finally:
            self.is_inferencing = False

    def detect_lie_bottle_in_frame(self, img, aim_x: int) -> bool:
        if not self.detection_trigger_allowed():
            return False

        results = self.model_grab(img, verbose=False)
        candidates = []
        for r in results:
            for box in r.boxes:
                cls_name = self.model_grab.names[int(box.cls[0])]
                if cls_name not in self.GRAB_CLASSES:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                passed, conf, reason = self.box_passes_lie_discovery_filters(
                    box, x1, y1, x2, y2, img.shape,
                    use_seek_thresholds=(self.task_state == TASK_SEEK_LYING and not self.post_collapse_use_normal_lie_logic),
                    cls_name=cls_name,
                )
                if self.draw_all_grab_detections:
                    color = (0, 220, 0) if passed else (80, 80, 80)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        img,
                        f'{cls_name}/{self.category_short_name(cls_name)} {conf:.2f} {reason[:18]}',
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                    )
                if not passed:
                    continue
                tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
                # 先按接近画面中心排序，再按置信度排序。撞倒后优先找刚刚被外置相机锁定的类别，
                # 但不强制只找它，避免内置模型偶发输出相近类别时完全丢失。
                expected_penalty = 0
                if (
                    self.task_state == TASK_SEEK_LYING
                    and self.post_collapse_prefer_expected_class
                    and self.expected_lie_cls_after_collapse is not None
                    and cls_name != self.expected_lie_cls_after_collapse
                ):
                    expected_penalty = 45
                candidates.append((abs(tx - aim_x) + expected_penalty, -conf, cls_name, tx, ty, (x1, y1, x2, y2)))

        if not candidates:
            if self.hold_lie_confirmation_on_miss():
                self.brake_for_lie_candidate()
                required_frames = self.get_current_lie_required_frames()
                cv2.putText(
                    img,
                    f'lying hold {self.lie_confirm_count}/{required_frames} miss {self.lie_miss_count}/{self.lying_confirm_miss_tolerance_frames}',
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    (0, 255, 255),
                    2,
                )
                return False
            return False

        if self.lie_pending_tx is not None and self.lie_confirm_count > 0:
            candidates.sort(key=lambda item: (math.hypot(item[3] - self.lie_pending_tx, item[4] - self.lie_pending_ty), item[1], item[0]))
        else:
            candidates.sort(key=lambda item: (item[0], item[1]))
        best = candidates[0]
        cls_name, tx, ty, box_xyxy = best[2], best[3], best[4], best[5]

        required_frames = self.get_current_lie_required_frames()
        stable_px = self.get_current_lie_stable_px()

        # 防单帧误检：覆盖阶段适中确认；撞倒后寻找阶段用较短确认，避免漏掉已经倒下的瓶子。
        if not self.update_lie_confirmation(cls_name, tx, ty, required_frames, stable_px):
            self.log_detection_info(
                '内置相机躺瓶候选',
                cls_name,
                conf=-best[1],
                tx=tx,
                ty=ty,
                extra=f'确认={self.lie_confirm_count}/{required_frames}，状态={self.task_state}',
            )
            self.brake_for_lie_candidate()
            cv2.putText(
                img,
                f'lying candidate {self.lie_confirm_count}/{required_frames}',
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            return False

        self.locked_grab_cls = cls_name
        self.log_detection_info(
            '内置相机确认躺瓶目标',
            cls_name,
            conf=-best[1],
            tx=tx,
            ty=ty,
            extra='已锁定，准备进入夹取对准',
            throttle_sec=0.0,
        )
        self.smooth_tx, self.smooth_ty = tx, ty
        # v22：如果 PCA 角度暂时不可用，不再默认为 0 度。
        # 过去角度不可用时返回 0，会把“还没校准好”的目标误认为已经竖直，从而提前夹取。
        self.smooth_angle = get_bottle_angle_and_draw(img, *box_xyxy)
        self.anchor_tx, self.anchor_ty = self.smooth_tx, self.smooth_ty

        self.aligned_grab_count = 0
        self.lost_patience = 0
        self.seek_lost_frames = 0
        self.z_locked = False
        self.pid_x_grab.reset()
        self.pid_y_grab.reset()
        self.pid_z_grab.reset()
        self.reset_lie_confirmation()
        return True

    def align_grab_with_internal_camera(self, img, aim_x: int, h: int):
        if self.grab_align_start_time is None:
            self.grab_align_start_time = time.time()
        if time.time() - self.grab_align_start_time > self.grab_max_align_sec:
            self.get_logger().warn(
                f'躺瓶对准超过 {self.grab_max_align_sec:.1f}s，判定为误检/不可达目标，停止视觉接管并返回断点。'
            )
            self.resume_after_failed_handling()
            return

        aim_y = h // 2 - 20
        results = self.model_grab(img, verbose=False)
        candidates = []
        for r in results:
            for box in r.boxes:
                cls_name = self.model_grab.names[int(box.cls[0])]
                if cls_name != self.locked_grab_cls:
                    if not self.grab_tracking_allow_any_grab_class or cls_name not in self.GRAB_CLASSES:
                        continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                passed_track = self.box_passes_lie_tracking_filters(box, x1, y1, x2, y2, img.shape, cls_name=cls_name)
                if self.draw_all_grab_detections:
                    color = (0, 220, 0) if passed_track else (80, 80, 80)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, f'TRACK {cls_name}/{self.category_short_name(cls_name)}', (x1, max(18, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                if not passed_track:
                    continue
                tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
                class_penalty = 0 if cls_name == self.locked_grab_cls else 35
                if (
                    self.grab_from_collapse
                    and self.post_collapse_prefer_expected_class
                    and self.expected_lie_cls_after_collapse is not None
                    and cls_name != self.expected_lie_cls_after_collapse
                ):
                    class_penalty += 35
                candidates.append((tx, ty, (x1, y1, x2, y2), cls_name, class_penalty))

        target_box = None
        if candidates:
            candidates.sort(key=lambda item: math.hypot(item[0] - self.anchor_tx, item[1] - self.anchor_ty) + item[4])
            best_dist = math.hypot(candidates[0][0] - self.anchor_tx, candidates[0][1] - self.anchor_ty)
            if best_dist < self.MAX_TRACKING_DIST:
                target_box = candidates[0][2]
                self.locked_grab_cls = candidates[0][3]
                self.anchor_tx, self.anchor_ty = candidates[0][0], candidates[0][1]

        if target_box is None:
            self.grab_tracking_miss_count += 1
            self.drive_chassis(0, 0, 0)
            if self.grab_tracking_miss_count <= self.grab_aligned_miss_tolerance_frames:
                cv2.putText(img, f'grab hold miss {self.grab_tracking_miss_count}/{self.grab_aligned_miss_tolerance_frames}',
                            (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)
                return
            self.lost_patience += 1
            if self.lost_patience > self.tracking_lost_patience_frames:
                if (
                    self.grab_from_collapse
                    and self.post_collapse_reseek_on_align_lost
                    and self.post_collapse_reseek_count < self.post_collapse_reseek_max_times
                ):
                    self.post_collapse_reseek_count += 1
                    self.get_logger().warn(
                        f'撞倒后的躺瓶对准中丢失，返回 SEEK_LYING 重新找瓶 '
                        f'({self.post_collapse_reseek_count}/{self.post_collapse_reseek_max_times})。'
                    )
                    self.drive_chassis(0, 0, 0)
                    self.reset_vision_tracking(preserve_collapse_context=True)
                    self.task_state = TASK_SEEK_LYING
                    self.action_in_progress = True
                    self._timer_post_collapse_reseek = self.create_timer(
                        self.post_collapse_reseek_delay_sec,
                        self._finish_post_collapse_reseek_delay,
                    )
                else:
                    self.get_logger().warn('躺瓶跟踪丢失，返回断点继续覆盖。')
                    if self.breakpoint_pose is not None:
                        self.resume_after_failed_handling()
                    else:
                        self.task_state = TASK_COVERAGE_NAV
            return

        self.lost_patience = 0
        self.grab_tracking_miss_count = 0
        x1, y1, x2, y2 = target_box
        tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
        self.log_detection_info(
            '内置相机对准跟踪目标',
            self.locked_grab_cls,
            tx=tx,
            ty=ty,
            extra=f'err_x={tx - aim_x:.0f}px，err_y={ty - aim_y:.0f}px，状态={self.task_state}',
        )
        raw_angle = get_bottle_angle_and_draw(img, x1, y1, x2, y2)

        self.smooth_tx = self.ALPHA * tx + (1 - self.ALPHA) * self.smooth_tx
        self.smooth_ty = self.ALPHA * ty + (1 - self.ALPHA) * self.smooth_ty
        angle_valid = raw_angle is not None
        if angle_valid:
            if self.smooth_angle is None:
                self.smooth_angle = raw_angle
            else:
                self.smooth_angle = self.ALPHA * raw_angle + (1 - self.ALPHA) * self.smooth_angle
        err_x, err_y = self.smooth_tx - aim_x, self.smooth_ty - aim_y

        angle_abs = abs(self.smooth_angle) if self.smooth_angle is not None else 999.0
        if not angle_valid:
            # 角度识别不可靠时，绝不能按 0 度处理，否则会提前夹取。
            self.z_locked = False
        elif self.z_locked:
            if angle_abs > self.grab_angle_unlock_deg:
                self.z_locked = False
        else:
            if angle_abs <= self.grab_angle_lock_deg:
                self.z_locked = True

        post_collapse_far_y = 0.0
        post_collapse_too_far = False
        post_collapse_y_ready = False
        if self.grab_from_collapse:
            # err_y < 0 表示目标中心在抓取目标线的上方，通常对应“还偏远”。
            # v29：撞倒后的瓶子前后方向不再要求压到 ±10px；只要处于机械爪可覆盖的范围，
            # 就允许直接夹取，避免底盘前后反复修正导致振荡。
            post_collapse_far_y = max(0.0, -float(err_y))
            post_collapse_too_far = post_collapse_far_y > self.post_collapse_too_far_y_px
            post_collapse_y_ready = (
                err_y >= -self.post_collapse_y_upper_accept_px
                and err_y <= self.post_collapse_y_lower_accept_px
            )
            center_ready = (
                abs(err_x) <= self.grab_final_center_x_px
                and post_collapse_y_ready
            )
        else:
            # V35：普通躺瓶也不要强行把前后误差压到 ±grab_final_center_y_px。
            # 只要目标处于机械爪可覆盖的前后范围，就允许进入最终夹取确认，
            # 避免底盘前后反复追逐检测框 y 中心而震荡。
            normal_y_ready = (
                err_y >= -self.post_collapse_y_upper_accept_px
                and err_y <= self.post_collapse_y_lower_accept_px
            )
            center_ready = (
                abs(err_x) <= self.grab_final_center_x_px
                and normal_y_ready
            )
        angle_ready = angle_valid and self.smooth_angle is not None and angle_abs <= self.grab_final_angle_deg
        if self.grab_from_collapse and self.post_collapse_allow_grab_when_angle_locked:
            # 有些撞倒后的瓶子 PCA 角度会在临界处抖动；只要已经进入 z_locked，
            # 且角度没有超过解锁阈值，就允许最终确认继续累计。
            angle_ready = angle_ready or (self.z_locked and self.smooth_angle is not None and angle_abs <= self.grab_angle_unlock_deg)
        final_ready = center_ready and angle_ready and self.z_locked and not post_collapse_too_far

        cv2.putText(
            img,
            f'final {self.aligned_grab_count}/{self.REQUIRED_ALIGNED_FRAMES} '
            f'ex={err_x:.0f} ey={err_y:.0f} ang={angle_abs:.1f} valid={int(angle_valid)}',
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255) if final_ready else (0, 165, 255),
            2,
        )

        if self.grab_from_collapse:
            cv2.putText(
                img,
                f'post-collapse upper={post_collapse_far_y:.0f}px too_far={int(post_collapse_too_far)} y_ready={int(post_collapse_y_ready)} grab_x={self.select_grab_arm_x(err_y):.3f}',
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255) if not post_collapse_too_far else (0, 0, 255),
                2,
            )

        if final_ready:
            self.grab_aligned_miss_count = 0
            self.aligned_grab_count += 1
            if self.aligned_grab_count >= self.REQUIRED_ALIGNED_FRAMES:
                self.drive_chassis(0, 0, 0)
                self.current_grab_err_y = float(err_y)
                self.current_grab_arm_x = self.select_grab_arm_x(err_y)
                if self.grab_from_collapse:
                    self.get_logger().info(
                        f'撞倒后躺瓶最终对准完成：err_y={err_y:.0f}px，'
                        f'采用机械臂前伸 x={self.current_grab_arm_x:.3f}m。'
                    )
                self.task_state = TASK_GRABBING
                self.execute_grabbing_pipeline()
        else:
            # v22：只要中心或角度没有同时满足最终阈值，就立即清空最终确认帧。
            # 不再沿用“对准丢帧容忍”继续累计，避免差一点角度时提前夹取。
            if center_ready and not post_collapse_too_far:
                self.aligned_grab_count = max(0, self.aligned_grab_count - 1)
            else:
                self.aligned_grab_count = 0
            self.grab_aligned_miss_count = 0
            vx = self.pid_x_grab.compute(-err_y)

            # V35：所有躺瓶都做前后死区、缩放和限幅。
            # 原先只有“撞倒后的瓶子”启用这套逻辑，普通躺瓶会一直用 PID 追踪
            # 会抖动的 y 中心点，导致前进/后退震荡。
            if abs(err_y) <= self.post_collapse_vx_deadband_px:
                vx = 0.0
            else:
                vx *= self.post_collapse_vx_scale
                if self.post_collapse_vx_max > 0.0:
                    vx = max(-self.post_collapse_vx_max, min(self.post_collapse_vx_max, vx))

            if (
                self.grab_from_collapse
                and self.post_collapse_block_forward_when_upper
                and err_y < -self.post_collapse_far_y_threshold_px
                and vx > 0.0
            ):
                # 被撞倒的瓶子已经在夹爪前方；继续向前会把瓶子推走。
                vx = 0.0

            vy = -self.pid_y_grab.compute(err_x)
            near_center_for_rotation = (
                abs(err_x) <= self.grab_rotation_xy_gate_px
                and abs(err_y) <= self.grab_rotation_xy_gate_px
            )
            if near_center_for_rotation and not self.z_locked:
                # 接近画面中心后，降低平移速度，把主要控制权交给角度 PID，减少“边平移边提前夹”的情况。
                vx *= self.grab_final_slow_xy_scale
                vy *= self.grab_final_slow_xy_scale
            if self.z_locked:
                vz = 0.0
            elif (not angle_valid) or self.smooth_angle is None:
                vz = 0.0
            elif self.grab_rotate_only_when_near_center and not near_center_for_rotation:
                # 先平移到抓取工作区附近，再转向。这样误检时不会一进入对准就原地旋转。
                vz = 0.0
            else:
                vz = -self.pid_z_grab.compute(self.smooth_angle)
            self.drive_chassis(vx, vy, vz)

    # =========================
    # 外置相机：只检测竖瓶子集合 / 对准 / 撞倒
    # =========================
    def external_cam_cb(self, msg: Image):
        if self.action_in_progress or self.is_inferencing:
            return
        if self.task_state not in [TASK_COVERAGE_NAV, TASK_ALIGN_COLLAPSE]:
            return

        self.is_inferencing = True
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            h, w = img.shape[:2]
            aim_x = w // 2

            if self.task_state == TASK_COVERAGE_NAV:
                found = self.detect_vertical_bottle_in_frame(img, aim_x)
                if found:
                    self.begin_interrupt_for_vertical_bottle()
                else:
                    cv2.putText(img, 'COVERAGE: scanning vertical bottle', (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

            elif self.task_state == TASK_ALIGN_COLLAPSE:
                self.align_collapse_with_external_camera(img, aim_x)

            if self.show_debug_image:
                cv2.imshow('External Impact View', img)
                cv2.waitKey(1)
        finally:
            self.is_inferencing = False

    def detect_vertical_bottle_in_frame(self, img, aim_x: int) -> bool:
        if not self.detection_trigger_allowed():
            return False

        results = self.model_collapse(img, verbose=False)
        candidates = []
        rejected_by_shape = 0
        rejected_by_class = 0
        for r in results:
            for box in r.boxes:
                cls_name = self.model_collapse.names[int(box.cls[0])]
                if cls_name not in self.VERTICAL_CLASSES:
                    rejected_by_class += 1
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                passed, conf = self.box_passes_discovery_filters(box, x1, y1, x2, y2, img.shape)
                if not passed:
                    continue
                vertical_ok, _ = self.box_passes_vertical_shape_filter(x1, y1, x2, y2, img.shape)
                if not vertical_ok:
                    rejected_by_shape += 1
                    continue
                tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
                if self.show_debug_image:
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 180, 255), 2)
                    cv2.putText(
                        img,
                        f'VERT {cls_name}/{self.category_short_name(cls_name)} {conf:.2f}',
                        (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 180, 255),
                        1,
                    )
                candidates.append((abs(tx - aim_x), -conf, cls_name, tx, ty, (x1, y1, x2, y2)))

        if rejected_by_class or rejected_by_shape:
            cv2.putText(
                img,
                f'ext reject class:{rejected_by_class} shape:{rejected_by_shape}',
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (160, 160, 255),
                2,
            )

        if not candidates:
            self.reset_vertical_confirmation()
            return False

        candidates.sort(key=lambda item: (item[0], item[1]))
        best = candidates[0]
        cls_name, tx, ty = best[2], best[3], best[4]

        # 防单帧误检：连续稳定多帧后才真正取消 Nav2。
        if not self.update_vertical_confirmation(cls_name, tx, ty):
            self.log_detection_info(
                '外置相机竖瓶候选',
                cls_name,
                conf=-best[1],
                tx=tx,
                ty=ty,
                extra=f'确认={self.vertical_confirm_count}/{self.discovery_confirm_frames}，状态={self.task_state}',
            )
            cv2.putText(
                img,
                f'vertical candidate {self.vertical_confirm_count}/{self.discovery_confirm_frames}',
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            return False

        self.locked_collapse_cls = cls_name
        self.log_detection_info(
            '外置相机确认竖瓶目标',
            cls_name,
            conf=-best[1],
            tx=tx,
            ty=ty,
            extra='已锁定，准备暂停覆盖并撞倒',
            throttle_sec=0.0,
        )
        self.anchor_tx, self.anchor_ty = tx, ty
        self.collapse_smooth_tx = float(tx)
        self.collapse_align_start_time = None
        self.aligned_collapse_count = 0
        self.lost_patience = 0
        self.pid_yaw_collapse.reset()
        self.reset_vertical_confirmation()
        return True

    def _start_align_collapse(self):
        self.destroy_timer_safe('_timer_prep_collapse')
        self.action_in_progress = False
        self.task_state = TASK_ALIGN_COLLAPSE
        self.collapse_align_start_time = time.time()
        self.get_logger().info(
            f'进入竖瓶对准阶段。aim_x 偏置={self.collapse_aim_x_offset_px:.0f}px，'
            f'死区={self.DEADZONE_X_COLLAPSE:.0f}px，连续对准={self.collapse_required_aligned_frames}帧。'
        )

    def align_collapse_with_external_camera(self, img, aim_x: int):
        if self.collapse_align_start_time is None:
            self.collapse_align_start_time = time.time()
        if time.time() - self.collapse_align_start_time > self.collapse_align_timeout_sec:
            self.get_logger().warn(
                f'竖瓶对准超过 {self.collapse_align_timeout_sec:.1f}s，放弃本次处理并返回断点。'
            )
            self.resume_after_failed_handling()
            return

        results = self.model_collapse(img, verbose=False)
        candidates = []
        for r in results:
            for box in r.boxes:
                if self.model_collapse.names[int(box.cls[0])] == self.locked_collapse_cls:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
                    candidates.append((tx, ty, (x1, y1, x2, y2)))

        target_box = None
        if candidates:
            candidates.sort(key=lambda item: math.hypot(item[0] - self.anchor_tx, item[1] - self.anchor_ty))
            if math.hypot(candidates[0][0] - self.anchor_tx, candidates[0][1] - self.anchor_ty) < self.collapse_tracking_max_dist_px:
                target_box = candidates[0][2]
                self.anchor_tx, self.anchor_ty = candidates[0][0], candidates[0][1]

        if target_box is None:
            self.lost_patience += 1
            self.drive_chassis(0, 0, 0)
            if self.lost_patience > 50:
                self.get_logger().warn('竖瓶跟踪丢失，返回断点继续覆盖。')
                self.resume_after_failed_handling()
            return

        self.lost_patience = 0
        tx = ((target_box[0] + target_box[2]) // 2)
        if self.collapse_smooth_tx is None:
            self.collapse_smooth_tx = float(tx)
        else:
            self.collapse_smooth_tx = (
                self.collapse_smooth_alpha * float(tx)
                + (1.0 - self.collapse_smooth_alpha) * float(self.collapse_smooth_tx)
            )

        desired_aim_x = float(aim_x) + self.collapse_aim_x_offset_px
        err_x = self.collapse_smooth_tx - desired_aim_x
        self.log_detection_info(
            '外置相机对准跟踪竖瓶',
            self.locked_collapse_cls,
            tx=self.collapse_smooth_tx,
            ty=(target_box[1] + target_box[3]) // 2,
            extra=f'err_x={err_x:.0f}px，对准={self.aligned_collapse_count}/{self.collapse_required_aligned_frames}',
        )

        # 调试可视化：蓝线是相机中心，黄线是实际撞击 aim_x（加了偏置），红点是平滑后的目标中心。
        ih = img.shape[0]
        cv2.line(img, (int(aim_x), 0), (int(aim_x), ih), (255, 0, 0), 1)
        cv2.line(img, (int(desired_aim_x), 0), (int(desired_aim_x), ih), (0, 255, 255), 2)
        cv2.circle(img, (int(self.collapse_smooth_tx), (target_box[1] + target_box[3]) // 2), 5, (0, 0, 255), -1)
        cv2.putText(
            img,
            f'collapse err_x={err_x:.1f}px tof_med={self.get_filtered_tof_mm()}mm aligned={self.aligned_collapse_count}/{self.collapse_required_aligned_frames}',
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),
            2,
        )

        if abs(err_x) < self.DEADZONE_X_COLLAPSE:
            self.aligned_collapse_count += 1
            self.drive_chassis(0, 0, 0)
            if self.aligned_collapse_count >= self.collapse_required_aligned_frames:
                self.drive_chassis(0, 0, 0)
                self.task_state = TASK_COLLAPSING
                self.action_in_progress = True
                self.get_logger().info('竖瓶已稳定对准，短暂停车采样 ToF 后执行撞击。')
                self._timer_collapse_settle = self.create_timer(
                    self.collapse_settle_before_impact_sec,
                    self.execute_collapse_pipeline,
                )
        else:
            self.aligned_collapse_count = 0
            vz = max(-self.collapse_yaw_max_cmd, min(self.pid_yaw_collapse.compute(err_x), self.collapse_yaw_max_cmd))
            self.drive_chassis(0, 0, vz)

    def _finish_post_collapse_reseek_delay(self):
        self.destroy_timer_safe('_timer_post_collapse_reseek')
        self.action_in_progress = False
        self.task_state = TASK_SEEK_LYING

    # =========================
    # 夹取动作：改动点是“夹住后不再打开爪子”，而是去投放点
    # =========================
    def select_grab_arm_x(self, err_y: Optional[float] = None) -> float:
        """根据当前场景选择夹取时机械臂前伸距离。

        普通躺瓶使用 grab_arm_x。
        被撞倒后的瓶子如果还在画面中间偏上，不再让底盘继续前推，
        而是使用更大的 x 前伸距离补偿，避免把瓶子推着走。
        """
        if not (self.grab_from_collapse and self.post_collapse_dynamic_grab_x):
            return float(self.grab_arm_x)
        if err_y is None:
            err_y = self.current_grab_err_y
        if err_y is not None and float(err_y) < -self.post_collapse_far_y_threshold_px:
            return float(self.post_collapse_grab_arm_x_far)
        return float(self.post_collapse_grab_arm_x_near)

    def execute_grabbing_pipeline(self):
        self.action_in_progress = True
        self.drive_chassis(0, 0, 0)
        self.speak_event('start_grab', repeat_cooldown_sec=6.0)
        self._timer_grab_0 = self.create_timer(0.5, self._grab_step_1)

    def _grab_step_1(self):
        self.destroy_timer_safe('_timer_grab_0')
        grab_x = float(self.current_grab_arm_x if self.current_grab_arm_x is not None else self.grab_arm_x)
        self.get_logger().info(f'执行夹取下降：机械臂 x={grab_x:.3f}m, z=0.010m')
        self.send_arm_goal(grab_x, 0.010)
        self._timer_grab_2 = self.create_timer(1.5, self._grab_step_2)

    def _grab_step_2(self):
        self.destroy_timer_safe('_timer_grab_2')
        self.send_gripper_goal(2, 0.5)  # 闭合，夹住
        self._timer_grab_3 = self.create_timer(2.0, self._grab_step_3)

    def _grab_step_3(self):
        self.destroy_timer_safe('_timer_grab_3')

        # 夹爪闭合后立即记录类别，并直接抬到收纳盒投放高度运输。
        # 这样到达投放点时只需要伸入盒口开爪，不再临时抬臂。
        carry_cls, carry_category = self.update_current_carry_from_tracking_context()
        if self.bin_drop_enabled:
            transport_z = self.get_current_bin_drop_arm_z()
            self.get_logger().info(
                f'已夹住目标，立即抬高运输：类别={carry_cls}({self.target_display_name(carry_cls)})，'
                f'分类={self.category_display_name(carry_cls)}，运输高度 z={transport_z:.2f}m。'
            )
            self.send_arm_goal(self.bin_drop_arm_lift_x, transport_z)
            self._timer_grab_finish = self.create_timer(self.bin_drop_lift_wait_sec, self._grab_finish)
        else:
            self.send_arm_goal(0.16, 0.10)  # 原低风险运输姿态
            self._timer_grab_finish = self.create_timer(1.5, self._grab_finish)

    def _grab_finish(self):
        self.destroy_timer_safe('_timer_grab_finish')
        self.action_in_progress = False

        # 必须先记录类别，再清理 expected_lie_cls_after_collapse。
        # 如果 _grab_step_3 已经记录过，这里会保持一致；若中途缺失则再兜底记录一次。
        if self.current_carry_cls is None:
            self.update_current_carry_from_tracking_context()

        if self.current_carry_category == 'unknown':
            category_name = '未知类别，默认按饮料瓶'
        else:
            category_name = self.category_display_name(self.current_carry_cls)

        self.speak_event('grab_done', repeat_cooldown_sec=6.0)
        self.get_logger().info(
            f'目标已夹住：类别={self.current_carry_cls}({self.target_display_name(self.current_carry_cls)})，分类={category_name}，准备导航到对应投放点。'
        )

        self.grab_from_collapse = False
        self.expected_lie_cls_after_collapse = None
        self.post_collapse_reseek_count = 0
        self.navigate_to_dropoff()

    def navigate_to_dropoff(self):
        self.task_state = TASK_NAV_TO_DROPOFF
        pose = self.get_dropoff_pose_for_current_target()

        if self.current_carry_category == 'can':
            self.speak_event('go_can_area', repeat_cooldown_sec=6.0)
            self.get_logger().info(
                f'前往易拉罐投放点: X={self.can_dropoff_x:.2f}, '
                f'Y={self.can_dropoff_y:.2f}, Yaw={self.can_dropoff_yaw:.2f}'
            )
        else:
            self.speak_event('go_bottle_area', repeat_cooldown_sec=6.0)
            self.get_logger().info(
                f'前往饮料瓶投放点: X={self.dropoff_x:.2f}, '
                f'Y={self.dropoff_y:.2f}, Yaw={self.dropoff_yaw:.2f}'
            )

        self.send_single_nav_goal(pose, NAV_MODE_DROPOFF)

    # =========================
    # 竖瓶撞倒动作：撞倒后不恢复覆盖，而是进入 SEEK_LYING 用内置相机找躺瓶
    # =========================
    def get_collapse_impact_arm_z(self) -> float:
        """返回竖瓶撞击时的机械臂高度。

        v28 默认比低位撞击方案更高，让闭合后的机械爪以更接近“竖直向下”的姿态
        接触瓶身，减少低位撞击时擦边、推偏或撞不到的问题。
        """
        if self.locked_collapse_cls in self.TALL_GROUP:
            return self.collapse_arm_z_tall
        return self.collapse_arm_z_short

    def execute_collapse_pipeline(self):
        self.destroy_timer_safe('_timer_collapse_settle')
        self.action_in_progress = True
        self.drive_chassis(0, 0, 0)

        if self.collapse_close_gripper_before_impact:
            self.send_gripper_goal(2, self.collapse_gripper_power)  # 撞击前确保爪子闭合

        target_z = self.get_collapse_impact_arm_z()
        self.get_logger().info(
            f'进入竖瓶高位闭爪撞击姿态：目标={self.locked_collapse_cls}({self.target_display_name(self.locked_collapse_cls)})，'
            f'arm_x={self.collapse_arm_x:.2f}, arm_z={target_z:.3f}, gripper_closed={self.collapse_close_gripper_before_impact}'
        )
        self.send_arm_goal(self.collapse_arm_x, target_z)
        self._timer_collapse_2 = self.create_timer(self.collapse_arm_lower_wait_sec, self._collapse_step_2)

    def _collapse_step_2(self):
        self.destroy_timer_safe('_timer_collapse_2')
        self._timer_collapse_3 = self.create_timer(0.20, self._collapse_step_3)

    def _collapse_step_3(self):
        self.destroy_timer_safe('_timer_collapse_3')
        self.collapse_approach_steps = 0
        if self.collapse_tof_staged_approach_enabled:
            self.get_logger().info(
                f'进入 V28 ToF 分段靠近撞倒逻辑：先靠近到 <= {self.collapse_approach_threshold_mm:.0f}mm，'
                f'再按当前 ToF 距离执行最终撞击。'
            )
            self._collapse_check_tof_and_approach()
        else:
            self._collapse_start_legacy_impact()

    def _collapse_check_tof_and_approach(self):
        """V28 撞倒前 ToF 分段靠近。

        竖瓶已由外置相机稳定居中后，不再直接固定距离冲撞。
        先读取 ToF：
        - 若距离 > 阈值，慢速前进一个小步长，再停车重新读取；
        - 若距离 <= 阈值，进入最终撞击，最终前进距离使用当前 ToF 距离。
        """
        dist_mm = self.get_filtered_tof_mm()

        if dist_mm > self.collapse_approach_threshold_mm and self.collapse_approach_steps < self.collapse_approach_max_steps:
            self.collapse_approach_steps += 1
            step_time = self.collapse_approach_step_m / self.collapse_approach_speed
            self.get_logger().info(
                f'ToF靠近[{self.collapse_approach_steps}/{self.collapse_approach_max_steps}]：'
                f'当前距离={dist_mm}mm > {self.collapse_approach_threshold_mm:.0f}mm，'
                f'先前进 {self.collapse_approach_step_m:.2f}m 后重新读取。'
            )
            self.drive_chassis(vx=self.collapse_approach_speed, vy=0.0, vz=0.0)
            self._timer_collapse_approach_step = self.create_timer(step_time, self._collapse_after_approach_step)
            return

        if dist_mm > self.collapse_approach_threshold_mm and self.collapse_approach_steps >= self.collapse_approach_max_steps:
            self.get_logger().warn(
                f'ToF靠近达到最大步数 {self.collapse_approach_max_steps}，当前仍为 {dist_mm}mm，'
                f'为避免无限前推，将按当前距离上限执行最终撞击。'
            )

        self._collapse_start_final_tof_impact(dist_mm)

    def _collapse_after_approach_step(self):
        self.destroy_timer_safe('_timer_collapse_approach_step')
        self.drive_chassis(0, 0, 0)
        self._timer_collapse_approach_read = self.create_timer(
            self.collapse_approach_step_wait_sec,
            self._collapse_after_approach_read_wait,
        )

    def _collapse_after_approach_read_wait(self):
        self.destroy_timer_safe('_timer_collapse_approach_read')
        self._collapse_check_tof_and_approach()

    def _collapse_start_final_tof_impact(self, dist_mm: int):
        """最终撞击：距离小于阈值后，前进当前 ToF 距离。"""
        raw_target_distance_m = max(0.0, float(dist_mm) / 1000.0)
        target_distance_m = max(
            self.collapse_final_min_distance_m,
            min(self.collapse_final_max_distance_m, raw_target_distance_m),
        )
        speed = self.collapse_impact_speed
        travel_time = target_distance_m / speed
        travel_time = max(self.collapse_min_travel_time, min(self.collapse_max_travel_time, travel_time))

        self.get_logger().info(
            f'最终撞击：ToF当前距离={dist_mm}mm，按当前距离前进；'
            f'原始距离={raw_target_distance_m:.3f}m，'
            f'安全限制=[{self.collapse_final_min_distance_m:.2f}, {self.collapse_final_max_distance_m:.2f}]m，'
            f'实际前进≈{target_distance_m:.3f}m，速度={speed:.2f}m/s，时间={travel_time:.2f}s。'
        )
        self.drive_chassis(vx=speed, vy=0.0, vz=0.0)
        self._timer_collapse_finish = self.create_timer(travel_time, self._collapse_finish)

    def _collapse_start_legacy_impact(self):
        """旧撞击距离模式，保留作参数回退。"""
        dist_mm = self.get_filtered_tof_mm()

        if self.collapse_use_fixed_impact_distance:
            raw_target_distance_m = self.collapse_fixed_impact_distance_m
            distance_mode = 'fixed'
        else:
            raw_target_distance_m = max(
                0.0,
                ((dist_mm * self.collapse_tof_distance_gain) + self.collapse_extra_distance_mm) / 1000.0,
            )
            distance_mode = 'tof_gain'

        target_distance_m = max(self.collapse_min_distance_m, min(self.collapse_max_distance_m, raw_target_distance_m))
        speed = self.collapse_impact_speed
        travel_time = target_distance_m / speed
        travel_time = max(self.collapse_min_travel_time, min(self.collapse_max_travel_time, travel_time))

        self.get_logger().info(
            f'旧模式竖瓶高位闭爪撞击：mode={distance_mode}，ToF中值={dist_mm}mm，'
            f'fixed={self.collapse_fixed_impact_distance_m:.2f}m，ToF增益={self.collapse_tof_distance_gain:.2f}，'
            f'额外推过={self.collapse_extra_distance_mm:.0f}mm，'
            f'冲撞距离限制=[{self.collapse_min_distance_m:.2f}, {self.collapse_max_distance_m:.2f}]m，'
            f'原始距离={raw_target_distance_m:.2f}m，实际≈{target_distance_m:.2f}m，'
            f'时间={travel_time:.2f}s，速度={speed:.2f}m/s'
        )
        self.drive_chassis(vx=speed, vy=0.0, vz=0.0)
        self._timer_collapse_finish = self.create_timer(travel_time, self._collapse_finish)

    def _collapse_finish(self):
        self.destroy_timer_safe('_timer_collapse_finish')
        self.drive_chassis(0, 0, 0)
        # 撞倒后先恢复到躺瓶识别/对准前的安全姿态，再打开爪子进入内置相机躺瓶逻辑。
        self.send_arm_goal(self.collapse_restore_arm_x, self.collapse_restore_arm_z)
        self.send_gripper_goal(1, 0.5)  # 撞倒后打开，为下一步夹取做准备
        self.action_in_progress = True
        self.get_logger().info(
            f'竖瓶撞倒结束，恢复机械臂到 ({self.collapse_restore_arm_x:.2f}, {self.collapse_restore_arm_z:.2f})，'
            f'{self.collapse_restore_wait_sec:.1f}s 后进入躺瓶对准抓取逻辑。'
        )
        self._timer_after_collapse_seek = self.create_timer(self.collapse_restore_wait_sec, self._after_collapse_seek_lie)

    def _after_collapse_seek_lie(self):
        self.destroy_timer_safe('_timer_after_collapse_seek')
        # v12：reset 之前先保存刚刚被外置相机锁定并撞倒的类别。
        # 之后 SEEK/ALIGN 会把这个类别临时当作 force_lying，并优先选择它，
        # 避免撞倒后第一帧锁错、后续对准丢失。
        self.expected_lie_cls_after_collapse = self.locked_collapse_cls
        self.grab_from_collapse = True
        self.post_collapse_reseek_count = 0
        self.reset_vision_tracking(preserve_collapse_context=True)
        self.action_in_progress = False
        self.task_state = TASK_SEEK_LYING
        self.get_logger().info(
            f'竖瓶撞倒完成，开始用内置相机按普通躺瓶逻辑寻找倒地瓶并夹取。'
            f'预期类别={self.expected_lie_cls_after_collapse}({self.target_display_name(self.expected_lie_cls_after_collapse)})'
        )

    # =========================
    # 投放与返回续扫
    # =========================
    def update_current_carry_from_tracking_context(self):
        """从当前视觉锁定上下文中记录爪子里夹住的目标类别和分类。

        正常躺瓶流程优先使用 locked_grab_cls；竖瓶撞倒后夹取时，
        expected_lie_cls_after_collapse 作为兜底。该函数会在夹取后立即抬臂前调用，
        确保可以根据饮料瓶/易拉罐选择不同的运输/投放高度。
        """
        carry_cls = self.locked_grab_cls or self.expected_lie_cls_after_collapse
        self.current_carry_cls = carry_cls
        self.current_carry_category = self.get_target_category(carry_cls)
        return carry_cls, self.current_carry_category

    def get_current_bin_drop_arm_z(self) -> float:
        """当前分类对应的收纳盒投放高度。未知类别默认按饮料瓶盒处理。"""
        if self.current_carry_category == 'can':
            return self.can_bin_drop_arm_z
        return self.bottle_bin_drop_arm_z

    def execute_dropoff_pipeline(self):
        self.task_state = TASK_DROPPING
        self.action_in_progress = True
        self.drive_chassis(0, 0, 0)

        if self.bin_drop_enabled:
            drop_z = self.get_current_bin_drop_arm_z()
            self.get_logger().info(
                f'到达收纳盒投放点，机械臂已按收纳盒高度运输，准备直接伸入盒口投放：'
                f'类别={self.current_carry_cls}({self.target_display_name(self.current_carry_cls)})，'
                f'分类={self.category_display_name(self.current_carry_cls)}，投放高度 z={drop_z:.2f}m。'
            )
        else:
            self.get_logger().info('bin_drop_enabled=False，使用原来的低位开爪投放流程。')

        if self.bin_drop_enabled and self.dropoff_tof_align_enabled:
            self.dropoff_tof_align_steps = 0
            self.dropoff_tof_last_distance_mm = None
            self.dropoff_tof_align_start_time = time.time()
            self.dropoff_tof_near_confirm_count = 0
            self.dropoff_tof_session_id += 1
            if self.dropoff_tof_clear_history_on_start:
                self.tof_history.clear()
                self.last_valid_tof_time = 0.0
            side_name = '左移' if self.get_dropoff_tof_side_direction() > 0 else '右移'
            self.get_logger().info(
                f'[DROP_TOF][START][session={self.dropoff_tof_session_id}] 启动投放点 ToF 二次对准：'
                f'类别={self.current_carry_cls}({self.target_display_name(self.current_carry_cls)})，'
                f'分类={self.category_display_name(self.current_carry_cls)}，阈值={self.dropoff_tof_threshold_mm:.0f}mm，'
                f'横移方向={side_name}，单步={self.dropoff_tof_side_step_m:.2f}m，'
                f'clear_history={self.dropoff_tof_clear_history_on_start}，min_samples={self.dropoff_tof_min_fresh_samples}。'
            )
            self._timer_dropoff_tof_align_check = self.create_timer(
                self.dropoff_tof_initial_wait_sec,
                self._dropoff_tof_align_check,
            )
        else:
            self._timer_drop_1 = self.create_timer(0.5, self._drop_step_1)

    def get_dropoff_tof_side_direction(self) -> float:
        """返回投放点 ToF 搜索横移方向。

        ROS base_link 常规约定下 linear.y > 0 为左移。
        默认：饮料瓶投放点向右搜索，易拉罐投放点向左搜索。
        """
        if self.current_carry_category == 'can':
            return self.dropoff_tof_can_side_direction
        return self.dropoff_tof_bottle_side_direction

    def get_dropoff_tof_reading(self):
        """读取投放点 ToF 调试信息。

        返回 dict：dist_mm, age_sec, sample_count, samples, fresh。
        V31 不再直接无条件使用 get_filtered_tof_mm()，避免使用撞瓶或导航阶段残留的旧 history。
        """
        now = time.time()
        samples = list(self.tof_history)
        sample_count = len(samples)
        age_sec = now - self.last_valid_tof_time if self.last_valid_tof_time > 0.0 else float('inf')
        dist_mm = float(np.median(np.array(samples, dtype=np.float32))) if samples else float(self.current_tof_dist_mm)
        fresh = (
            sample_count >= self.dropoff_tof_min_fresh_samples
            and age_sec <= self.dropoff_tof_max_sample_age_sec
        )
        return {
            'dist_mm': dist_mm,
            'age_sec': age_sec,
            'sample_count': sample_count,
            'samples': samples,
            'fresh': fresh,
        }

    def log_dropoff_tof_state(self, state: str, reading=None, extra: str = ''):
        if not self.dropoff_tof_debug_enabled:
            return
        if reading is None:
            reading = self.get_dropoff_tof_reading()
        samples = reading.get('samples', [])
        if samples:
            sample_tail = ','.join(f'{s:.0f}' for s in samples[-min(5, len(samples)):])
        else:
            sample_tail = 'none'
        age_sec = reading.get('age_sec', float('inf'))
        age_text = 'inf' if math.isinf(age_sec) else f'{age_sec:.2f}'
        self.get_logger().info(
            f'[DROP_TOF][{state}][session={self.dropoff_tof_session_id}] '
            f'dist={reading.get("dist_mm", float("nan")):.0f}mm，'
            f'th={self.dropoff_tof_threshold_mm:.0f}mm，'
            f'fresh={reading.get("fresh", False)}，'
            f'samples={reading.get("sample_count", 0)}，age={age_text}s，'
            f'history_tail=[{sample_tail}]，'
            f'step={self.dropoff_tof_align_steps}/{self.dropoff_tof_max_steps}，'
            f'near_confirm={self.dropoff_tof_near_confirm_count}/{self.dropoff_tof_near_confirm_reads}'
            + (f'，{extra}' if extra else '')
        )

    def _dropoff_tof_align_check(self):
        self.destroy_timer_safe('_timer_dropoff_tof_align_check')
        self.drive_chassis(0, 0, 0)

        reading = self.get_dropoff_tof_reading()
        dist_mm = float(reading['dist_mm'])
        self.dropoff_tof_last_distance_mm = dist_mm
        self.log_dropoff_tof_state('CHECK', reading, '停车读取ToF')

        if not reading['fresh']:
            waited = time.time() - self.dropoff_tof_align_start_time if self.dropoff_tof_align_start_time else 0.0
            if waited < self.dropoff_tof_no_fresh_max_wait_sec:
                self.log_dropoff_tof_state(
                    'WAIT_FRESH',
                    reading,
                    f'等待新鲜ToF样本，已等待={waited:.2f}s/{self.dropoff_tof_no_fresh_max_wait_sec:.2f}s，暂不横移'
                )
                self._timer_dropoff_tof_align_check = self.create_timer(
                    self.dropoff_tof_side_wait_sec,
                    self._dropoff_tof_align_check,
                )
                return
            self.get_logger().warn(
                f'[DROP_TOF][NO_FRESH_TIMEOUT] {self.dropoff_tof_no_fresh_max_wait_sec:.1f}s 内没有足够新鲜 ToF 样本，'
                f'为避免卡死，将跳过投放点 ToF 二次对准并直接执行投放。'
            )
            self._timer_drop_1 = self.create_timer(0.05, self._drop_step_1)
            return

        if dist_mm <= self.dropoff_tof_threshold_mm:
            self.dropoff_tof_near_confirm_count += 1
            self.log_dropoff_tof_state('NEAR_SEEN', reading, 'ToF小于阈值，认为正前方检测到箱子，累计近距离确认')
            if self.dropoff_tof_near_confirm_count < self.dropoff_tof_near_confirm_reads:
                self._timer_dropoff_tof_align_check = self.create_timer(
                    self.dropoff_tof_side_wait_sec,
                    self._dropoff_tof_align_check,
                )
                return

            # V36：不再按 d-2cm 计算固定前进距离。
            # 改为 ToF 闭环前进：持续低速前进并反复读取 ToF，直到距离 <= dropoff_tof_forward_stop_mm 再投放。
            self.log_dropoff_tof_state(
                'FORWARD_START',
                reading,
                f'已连续确认箱子，开始ToF闭环前进，直到距离<={self.dropoff_tof_forward_stop_mm:.0f}mm再投放，'
                f'vx={self.dropoff_tof_forward_speed:.2f}m/s，timeout={self.dropoff_tof_forward_max_time_sec:.2f}s'
            )

            self.dropoff_tof_forward_end_time = time.time() + self.dropoff_tof_forward_max_time_sec
            self.dropoff_tof_forward_last_log_time = 0.0
            self.drive_chassis(vx=self.dropoff_tof_forward_speed, vy=0.0, vz=0.0)
            self._timer_dropoff_tof_forward_tick = self.create_timer(
                0.05,
                self._dropoff_tof_forward_tick,
            )
            return

        # 距离大于阈值，重置近距离确认。注意：这并不一定证明“没对准”，也可能是投放坐标离箱子本身偏远。
        self.dropoff_tof_near_confirm_count = 0
        if self.dropoff_tof_align_steps >= self.dropoff_tof_max_steps:
            self.get_logger().warn(
                f'[DROP_TOF][MAX_STEP] 横移搜索已达到最大步数，但 ToF={dist_mm:.0f}mm 仍大于阈值 '
                f'{self.dropoff_tof_threshold_mm:.0f}mm。将按当前位姿继续投放；请根据日志判断是阈值过小、箱子太远，还是横移方向不对。'
            )
            self._timer_drop_1 = self.create_timer(0.05, self._drop_step_1)
            return

        direction = self.get_dropoff_tof_side_direction()
        side_time = self.dropoff_tof_side_step_m / self.dropoff_tof_side_speed
        self.dropoff_tof_align_steps += 1
        side_name = '左移' if direction > 0 else '右移'
        self.log_dropoff_tof_state(
            'SIDE_START',
            reading,
            f'ToF大于阈值，执行{side_name}，vy={direction * self.dropoff_tof_side_speed:.2f}m/s，'
            f'距离={self.dropoff_tof_side_step_m:.2f}m，time={side_time:.2f}s'
        )
        self.drive_chassis(vx=0.0, vy=direction * self.dropoff_tof_side_speed, vz=0.0)
        self._timer_dropoff_tof_side_finish = self.create_timer(side_time, self._dropoff_tof_side_finish)

    def _dropoff_tof_side_finish(self):
        self.destroy_timer_safe('_timer_dropoff_tof_side_finish')
        self.drive_chassis(0, 0, 0)
        self.log_dropoff_tof_state('SIDE_FINISH', None, f'横移结束，等待 {self.dropoff_tof_side_wait_sec:.2f}s 后重新读取ToF')
        self._timer_dropoff_tof_align_check = self.create_timer(
            self.dropoff_tof_side_wait_sec,
            self._dropoff_tof_align_check,
        )

    def _dropoff_tof_forward_tick(self):
        reading = self.get_dropoff_tof_reading()
        dist_mm = float(reading['dist_mm'])
        self.dropoff_tof_last_distance_mm = dist_mm

        if reading['fresh'] and dist_mm <= self.dropoff_tof_forward_stop_mm:
            self.log_dropoff_tof_state(
                'FORWARD_REACHED',
                reading,
                f'ToF<={self.dropoff_tof_forward_stop_mm:.0f}mm，停止前进并开始投放'
            )
            self._dropoff_tof_forward_finish()
            return

        now = time.time()
        if now >= self.dropoff_tof_forward_end_time:
            self.get_logger().warn(
                f'[DROP_TOF][FORWARD_TIMEOUT] 前进超过 {self.dropoff_tof_forward_max_time_sec:.2f}s，'
                f'ToF={dist_mm:.0f}mm 仍未小于等于 {self.dropoff_tof_forward_stop_mm:.0f}mm，停止并投放。'
            )
            self._dropoff_tof_forward_finish()
            return

        # V36：持续发布前进速度，同时低频打印 ToF 状态，避免 20Hz 日志刷屏。
        if now - self.dropoff_tof_forward_last_log_time >= 0.25:
            self.dropoff_tof_forward_last_log_time = now
            self.log_dropoff_tof_state(
                'FORWARD_TICK',
                reading,
                f'继续前进，等待 ToF<={self.dropoff_tof_forward_stop_mm:.0f}mm'
            )

        self.drive_chassis(vx=self.dropoff_tof_forward_speed, vy=0.0, vz=0.0)

    def _dropoff_tof_forward_finish(self):
        self.destroy_timer_safe('_timer_dropoff_tof_forward_finish')
        self.destroy_timer_safe('_timer_dropoff_tof_forward_tick')
        self.drive_chassis(0, 0, 0)
        self.log_dropoff_tof_state('FORWARD_FINISH', None, '前进对准完成，开始执行收纳盒投放动作')
        self._timer_drop_1 = self.create_timer(0.05, self._drop_step_1)

    def _drop_step_1(self):
        self.destroy_timer_safe('_timer_drop_1')
        if not self.bin_drop_enabled:
            # 兼容旧逻辑：放低到地面高度再开爪。
            self.send_arm_goal(0.21, 0.0)
            self._timer_drop_2 = self.create_timer(1.2, self._drop_step_2)
            return

        # 新逻辑：夹取后已经抬高运输；到达投放点后直接保持高度伸入收纳盒口。
        drop_z = self.get_current_bin_drop_arm_z()
        self.send_arm_goal(self.bin_drop_arm_extend_x, drop_z)
        self._timer_drop_3 = self.create_timer(self.bin_drop_extend_wait_sec, self._drop_step_3)

    def _drop_step_2(self):
        self.destroy_timer_safe('_timer_drop_2')
        if not self.bin_drop_enabled:
            self.send_gripper_goal(1, 0.5)  # 打开，放下
            self._timer_drop_3 = self.create_timer(1.0, self._drop_step_3)
            return

        # 正常收纳盒逻辑不会走到这里，保留兜底：若被调用则重新伸入盒口。
        drop_z = self.get_current_bin_drop_arm_z()
        self.send_arm_goal(self.bin_drop_arm_extend_x, drop_z)
        self._timer_drop_3 = self.create_timer(self.bin_drop_extend_wait_sec, self._drop_step_3)

    def _drop_step_3(self):
        self.destroy_timer_safe('_timer_drop_3')
        if not self.bin_drop_enabled:
            self.send_arm_goal(0.16, 0.10)
            self._timer_drop_finish = self.create_timer(1.0, self._drop_finish)
            return

        # 到盒口上方后开爪，让瓶子/易拉罐落入收纳盒。
        self.send_gripper_goal(1, 0.5)
        self._timer_drop_4 = self.create_timer(self.bin_drop_open_wait_sec, self._drop_step_4)

    def _drop_step_4(self):
        self.destroy_timer_safe('_timer_drop_4')
        if not self.bin_drop_enabled:
            self.send_arm_goal(0.16, 0.10)
            self._timer_drop_finish = self.create_timer(1.0, self._drop_finish)
            return

        # v26：开爪投放后，先不要降回原始低位姿态。
        # 先把机械臂收回并抬高到后退安全姿态，再执行底盘后退，防止打开的机械爪勾住收纳箱边缘。
        self.get_logger().info(
            f'投放后准备后退：先抬高/收回机械臂到安全后退姿态 '
            f'({self.dropoff_backoff_arm_x:.2f}, {self.dropoff_backoff_arm_z:.2f})。'
        )
        self.send_arm_goal(self.dropoff_backoff_arm_x, self.dropoff_backoff_arm_z)
        self._timer_drop_finish = self.create_timer(self.dropoff_backoff_arm_wait_sec, self._drop_finish)

    def _drop_finish(self):
        self.destroy_timer_safe('_timer_drop_finish')
        self.drive_chassis(0, 0, 0)
        self.get_logger().info(
            f'投放完成：类别={self.current_carry_cls}({self.target_display_name(self.current_carry_cls)})，分类={self.category_display_name(self.current_carry_cls)}。'
        )

        if self.dropoff_backoff_enabled and self.dropoff_backoff_distance_m > 0.0:
            backoff_time = self.dropoff_backoff_distance_m / self.dropoff_backoff_speed
            backoff_time = max(self.dropoff_backoff_min_time_sec, min(self.dropoff_backoff_max_time_sec, backoff_time))
            self.action_in_progress = True
            self.get_logger().info(
                f'机械臂保持高位后退避开收纳盒：距离≈{self.dropoff_backoff_distance_m:.2f}m，'
                f'速度={self.dropoff_backoff_speed:.2f}m/s，时间={backoff_time:.2f}s。'
            )
            self.drive_chassis(vx=-self.dropoff_backoff_speed, vy=0.0, vz=0.0)
            self._timer_drop_backoff_finish = self.create_timer(backoff_time, self._drop_backoff_finish)
            return

        self._lower_arm_after_backoff_or_finish()

    def _drop_backoff_finish(self):
        self.destroy_timer_safe('_timer_drop_backoff_finish')
        self.drive_chassis(0, 0, 0)
        self.get_logger().info('投放后退完成。')
        self._lower_arm_after_backoff_or_finish()

    def _lower_arm_after_backoff_or_finish(self):
        if self.bin_drop_enabled and self.dropoff_lower_after_backoff:
            self.get_logger().info(
                f'后退避开收纳盒后，再把机械臂降回低风险姿态 '
                f'({self.bin_drop_arm_retract_x:.2f}, {self.bin_drop_arm_retract_z:.2f})，准备返回覆盖打断点。'
            )
            self.send_arm_goal(self.bin_drop_arm_retract_x, self.bin_drop_arm_retract_z)
            self._timer_drop_lower_after_backoff_finish = self.create_timer(
                self.dropoff_lower_after_backoff_wait_sec,
                self._drop_lower_after_backoff_finish,
            )
            return
        self._finish_drop_and_return_to_breakpoint()

    def _drop_lower_after_backoff_finish(self):
        self.destroy_timer_safe('_timer_drop_lower_after_backoff_finish')
        self.get_logger().info('机械臂已降回低风险姿态，准备返回覆盖打断点。')
        self._finish_drop_and_return_to_breakpoint()

    def _finish_drop_and_return_to_breakpoint(self):
        self.action_in_progress = False
        self.current_carry_cls = None
        self.current_carry_category = None
        self._last_detection_log_time = {}
        self.return_to_breakpoint()

    def return_to_breakpoint(self):
        self.reset_vision_tracking()
        self.task_state = TASK_RETURN_BREAKPOINT
        self.speak_event('return_breakpoint', repeat_cooldown_sec=6.0)
        if self.breakpoint_pose is None:
            self.get_logger().warn('没有记录到断点，将直接继续覆盖当前航点。')
            self.task_state = TASK_COVERAGE_NAV
            self.send_next_coverage_goal()
            return
        self.send_single_nav_goal(self.breakpoint_pose, NAV_MODE_RETURN)

    def resume_after_failed_handling(self):
        self.drive_chassis(0, 0, 0)
        self.send_arm_goal(0.16, 0.10)
        self.send_gripper_goal(1, 0.5)
        self.action_in_progress = False
        self.trigger_cooldown_until = time.time() + self.failure_cooldown_sec
        self.speak_event('too_far', repeat_cooldown_sec=8.0)
        if self.breakpoint_pose is not None:
            self.get_logger().info('处理失败，返回断点后继续覆盖。')
            self.return_to_breakpoint()
        else:
            self.get_logger().info('处理失败，未记录断点，直接继续覆盖。')
            self.reset_vision_tracking()
            self.task_state = TASK_COVERAGE_NAV
            self.send_next_coverage_goal()

    # =========================
    # 退出清理
    # =========================
    def shutdown_safely(self):
        self.drive_chassis(0, 0, 0)
        try:
            self.send_arm_goal(0.16, 0.10)
            self.send_gripper_goal(1, 0.5)
        except Exception:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = IntegratedCoverageBottleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('捕获到终止指令，安全停车。')
    finally:
        node.shutdown_safely()
        node.destroy_node()
        if node.show_debug_image:
            cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
