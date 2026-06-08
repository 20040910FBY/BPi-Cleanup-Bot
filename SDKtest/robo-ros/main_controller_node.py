#!/usr/bin/env python3
import math
import time
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from cv_bridge import CvBridge

# 标准 ROS 消息
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
# RoboMaster 专有动作接口定义
from robomaster_msgs.action import MoveArm, GripperControl
# 若需要直接读取转接板ADC保留方案，可引入下行注释代码
# from robomaster_msgs.msg import SensorAdapter

from ultralytics import YOLO

# =================================================================
# 控制器模块保留
# =================================================================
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
    if roi.size == 0: return 0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    y_coords, x_coords = np.nonzero(edges)
    if len(x_coords) < 20: return 0
    pts = np.empty((len(x_coords), 2), dtype=np.float64)
    pts[:, 0], pts[:, 1] = x_coords, y_coords
    mean, eigenvectors, _ = cv2.PCACompute2(pts, np.empty((0)))
    dx, dy = eigenvectors[0, 0], eigenvectors[0, 1]
    center_x, center_y = int(mean[0, 0] + x1_c), int(mean[0, 1] + y1_c)
    cv2.line(img, (center_x, center_y), (int(center_x + dx * 60), int(center_y + dy * 60)), (255, 0, 255), 3)
    angle = math.degrees(math.atan2(dy, dx))
    return 90 - (angle + 180 if angle < 0 else angle)


# 状态机定义
STATE_SCAN_GRAB = 0
STATE_ALIGN_GRAB = 1
STATE_GRABBING = 2
STATE_SCAN_COLLAPSE = 3
STATE_ALIGN_COLLAPSE = 4


class RobomasterROSController(Node):
    def __init__(self):
        super().__init__('robomaster_main_controller')
        self.bridge = CvBridge()
        
        # 1. 订阅双相机流
        self.sub_internal_cam = self.create_subscription(Image, '/camera/image_color', self.internal_cam_cb, 1)
        self.sub_external_cam = self.create_subscription(Image, '/external_cam/image', self.external_cam_cb, 1)
        
        # 2. 预留ToF数据通道（方案A拓展接入点，可根据实测话题开启）
        # self.sub_sensor_adapter = self.create_subscription(SensorAdapter, '/sensor_adapter', self.adapter_cb, 10)
        self.current_tof_dist_mm = 300
        
        # 3. 发布底盘移动指令
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        
        # 4. 初始化动作客户端
        self.arm_client = ActionClient(self, MoveArm, '/move_arm')
        self.gripper_client = ActionClient(self, GripperControl, '/gripper')
        
        # 5. 加载 YOLO 模型
        self.model_collapse = YOLO("./best.pt")
        self.model_grab = YOLO("./best_ping.pt")
        self.TALL_GROUP = {"asamu", "kele-bottle", "kuang", "tea", "xuebi-bottle"}
        self.GRAB_CLASSES = {"asamu", "kele-bottle", "kele-metal", "kuang", "mozhua", "tea", "xuebi-bottle", "xuebi-metal"}
        
        # 6. 控制变量与系统锁初始化
        self.current_state = STATE_SCAN_GRAB
        self.mode_empty_start_time = time.time()
        self.MODE_SWITCH_TIMEOUT = 5.0
        self.REQUIRED_ALIGNED_FRAMES = 3
        self.aligned_grab_count = 0
        self.aligned_collapse_count = 0
        self.lost_patience = 0
        
        self.locked_grab_cls = None
        self.locked_collapse_cls = None
        self.anchor_tx, self.anchor_ty = None, None
        self.MAX_TRACKING_DIST = 150
        
        self.smooth_tx, self.smooth_ty, self.smooth_angle = None, None, None
        self.ALPHA = 0.25
        self.z_locked = False
        
        # PID 实例化
        self.pid_yaw_collapse = PID(kp=0.12, ki=0.01, kd=0.005)
        self.DEADZONE_X_COLLAPSE = 20
        self.pid_x_grab = PIDController(kp=0.002, ki=0.0002, kd=0.0005, min_out=0.015, max_out=0.1)
        self.pid_y_grab = PIDController(kp=0.002, ki=0.0002, kd=0.0005, min_out=0.015, max_out=0.1)
        self.pid_z_grab = PIDController(kp=0.5, ki=0.05, kd=0.5, min_out=1.5, max_out=25.0)

        # 锁保护：防止异步动作流（如手臂运动）未完成时后续帧一直发请求
        self.action_in_progress = False

        self.get_logger().info("等待 ROS 2 动作服务器连接中 (超时设为 5 秒)...")
        
        # 为等待动作服务器添加 5 秒超时保护
        if not self.arm_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("连接 /move_arm 动作服务器超时！请检查底层驱动是否正常发布了该动作。")
            raise RuntimeError("无法连接到机械臂动作服务器")
            
        if not self.gripper_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("连接 /gripper_control 动作服务器超时！请检查底层驱动是否正常发布了该动作。")
            raise RuntimeError("无法连接到机械爪动作服务器")
            
        self.get_logger().info("动作服务器成功连接。正在初始化初始位姿...")
        
        # 初始复位：打开爪子
        self.send_arm_goal(0.16, 0.10) # 注意单位为米，原x=160mm对应0.16m
        self.send_gripper_goal(1, 0.5) # OPEN=1, power=0.5
        time.sleep(1.0)
        self.get_logger().info("\n>>> 双摄 ROS 2 分布式防抖时序控制器已全面启动！ <<<")

    # 底层通讯控制接口封装
    def drive_chassis(self, vx=0.0, vy=0.0, vz=0.0):
        # 原SDK系统使用x前后, y左右, z旋转；ROS标准 Twist 消息同样映射：
        # linear.x 前后, linear.y 左右, angular.z 旋转角速度
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        # 注意：ROS标准中角速度单位为 rad/s。原PID可能输出的角度相关控制量需适当缩放
        # 这里进行单位适应转换（示例：假设原VZ输出量级作为转动参数，按0.02进行比例转换以适应弧度级控制）
        msg.angular.z = float(vz * 0.02) 
        self.pub_cmd_vel.publish(msg)

    def send_arm_goal(self, target_x_m, target_z_m):
        """ 发送手臂坐标动作请求 (单位化为 ROS 约定的“米”) """
        goal_msg = MoveArm.Goal()
        goal_msg.x = float(target_x_m)
        goal_msg.z = float(target_z_m)   # 原垂直参数映射为 ROS 标准模型的 Z 轴
        goal_msg.relative = False        # 采用基于 base_link 的绝对定位
        self.arm_client.send_goal_async(goal_msg)

    def send_gripper_goal(self, target_state, power=0.5):
        """ 控制夹爪状态：PAUSE=0, OPEN=1, CLOSE=2 """ #
        goal_msg = GripperControl.Goal()
        goal_msg.target_state = int(target_state) #
        goal_msg.power = float(power)             #
        self.gripper_client.send_goal_async(goal_msg)

    # -----------------------------------------------------------------
    # 躺瓶检测流程流回调：由内置相机 /camera/image_color 触发
    # -----------------------------------------------------------------
    def internal_cam_cb(self, msg):
        # 动作执行阻塞保护：当正处于闭环夹取/撞击动作时，抑制视觉处理干扰
        if self.action_in_progress: return
        
        # 仅在需要处理躺瓶状态机时运行
        if self.current_state not in [STATE_SCAN_GRAB, STATE_ALIGN_GRAB]: return
        
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w, _ = img.shape
        aim_x = w // 2

        # 状态 0：极速扫描躺瓶
        if self.current_state == STATE_SCAN_GRAB:
            self.drive_chassis(0, 0, 0)
            results = self.model_grab(img, verbose=False)
            candidates = []
            
            for r in results:
                for box in r.boxes:
                    cls_name = self.model_grab.names[int(box.cls[0])]
                    if cls_name in self.GRAB_CLASSES:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
                        candidates.append((abs(tx - aim_x), cls_name, tx, ty, (x1, y1, x2, y2)))

            if candidates:
                candidates.sort(key=lambda item: item[0])
                best_target = candidates[0]
                self.locked_grab_cls = best_target[1]
                
                self.smooth_tx, self.smooth_ty = best_target[2], best_target[3]
                self.smooth_angle = get_bottle_angle_and_draw(img, *best_target[4])
                self.anchor_tx, self.anchor_ty = self.smooth_tx, self.smooth_ty
                
                self.aligned_grab_count = 0
                self.lost_patience = 0
                self.z_locked = False
                self.pid_x_grab.reset()
                self.pid_y_grab.reset()
                self.pid_z_grab.reset()
                self.get_logger().info(f"躺瓶锁定：[{self.locked_grab_cls}]，建立实体锚点。切换至对准模式。")
                self.current_state = STATE_ALIGN_GRAB
            else:
                elapsed_time = time.time() - self.mode_empty_start_time
                cv2.putText(img, f"NO TARGET... SWITCH IN: {max(0, self.MODE_SWITCH_TIMEOUT - elapsed_time):.1f}s",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                
                if elapsed_time >= self.MODE_SWITCH_TIMEOUT:
                    self.get_logger().info("扫描超时，合并爪子并切换到外摄检索竖瓶模式。")
                    self.send_gripper_goal(2, 0.5) # CLOSE=2
                    self.mode_empty_start_time = time.time()
                    self.current_state = STATE_SCAN_COLLAPSE

        # 状态 1：对准躺瓶
        elif self.current_state == STATE_ALIGN_GRAB:
            aim_y = h // 2 - 20
            cv2.drawMarker(img, (aim_x, aim_y), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
            results = self.model_grab(img, verbose=False)
            candidates = []
            
            for r in results:
                for box in r.boxes:
                    cls_name = self.model_grab.names[int(box.cls[0])]
                    if cls_name == self.locked_grab_cls:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        candidates.append(((x1 + x2) // 2, (y1 + y2) // 2, (x1, y1, x2, y2), cls_name))

            target_box = None
            if candidates:
                if self.anchor_tx is None or self.anchor_ty is None:
                    candidates.sort(key=lambda item: abs(item[0] - aim_x))
                    best_candidate = candidates[0]
                else:
                    candidates.sort(key=lambda item: math.hypot(item[0] - self.anchor_tx, item[1] - self.anchor_ty))
                    closest = candidates[0]
                    if math.hypot(closest[0] - self.anchor_tx, closest[1] - self.anchor_ty) < self.MAX_TRACKING_DIST:
                        best_candidate = closest
                    else: best_candidate = None

                if best_candidate is not None:
                    target_box = best_candidate[2]
                    self.anchor_tx, self.anchor_ty = best_candidate[0], best_candidate[1]
                    cv2.rectangle(img, (target_box[0], target_box[1]), (target_box[2], target_box[3]), (0, 255, 0), 3)
                    cv2.circle(img, (int(self.anchor_tx), int(self.anchor_ty)), self.MAX_TRACKING_DIST, (0, 165, 255), 2)

            if target_box is None:
                self.lost_patience += 1
                self.drive_chassis(0, 0, 0)
                if self.lost_patience > 50:
                    self.locked_grab_cls = None
                    self.anchor_tx, self.anchor_ty = None, None
                    self.mode_empty_start_time = time.time()
                    self.current_state = STATE_SCAN_GRAB
            else:
                self.lost_patience = 0
                x1, y1, x2, y2 = target_box
                tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
                raw_angle = get_bottle_angle_and_draw(img, x1, y1, x2, y2)

                self.smooth_tx = self.ALPHA * tx + (1 - self.ALPHA) * self.smooth_tx
                self.smooth_ty = self.ALPHA * ty + (1 - self.ALPHA) * self.smooth_ty
                self.smooth_angle = self.ALPHA * raw_angle + (1 - self.ALPHA) * self.smooth_angle

                err_x, err_y = self.smooth_tx - aim_x, self.smooth_ty - aim_y
                
                if self.z_locked:
                    if abs(self.smooth_angle) > 8: self.z_locked = False
                else:
                    if abs(self.smooth_angle) < 5: self.z_locked = True

                aligned_xy = abs(err_x) < 15 and abs(err_y) < 15
                if aligned_xy and self.z_locked:
                    self.aligned_grab_count += 1
                    if self.aligned_grab_count >= self.REQUIRED_ALIGNED_FRAMES:
                        self.get_logger().info(f"极速对准达成！开始执行异步抓取任务流...")
                        self.drive_chassis(0, 0, 0)
                        self.current_state = STATE_GRABBING
                        # 启动状态机的动作序列
                        self.execute_grabbing_pipeline()
                else:
                    self.aligned_grab_count = 0
                    # 计算控制量：注意坐标控制系方向转换
                    vx = self.pid_x_grab.compute(-err_y)
                    vy = -self.pid_y_grab.compute(err_x)
                    vz = self.pid_z_grab.compute(self.smooth_angle) if not self.z_locked else 0
                    self.drive_chassis(vx, vy, vz)

        cv2.imshow("Internal Tracking View", img)
        cv2.waitKey(1)

    # -----------------------------------------------------------------
    # 竖瓶检索流回调：由外接USB相机 /external_cam/image 触发
    # -----------------------------------------------------------------
    def external_cam_cb(self, msg):
        if self.action_in_progress: return
        if self.current_state not in [STATE_SCAN_COLLAPSE, STATE_ALIGN_COLLAPSE]: return
        
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w = img.shape[:2]
        aim_x = w // 2

        # 状态 3：扫描竖瓶
        if self.current_state == STATE_SCAN_COLLAPSE:
            self.drive_chassis(0, 0, 0)
            results = self.model_collapse(img, verbose=False)
            candidates = []
            
            for r in results:
                for box in r.boxes:
                    cls_name = self.model_collapse.names[int(box.cls[0])]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    candidates.append((abs(((x1 + x2) // 2) - aim_x), cls_name, (x1 + x2) // 2, (y1 + y2) // 2, (x1, y1, x2, y2)))

            if candidates:
                candidates.sort(key=lambda item: item[0])
                best = candidates[0]
                self.locked_collapse_cls = best[1]
                self.anchor_tx, self.anchor_ty = best[2], best[3]
                
                self.aligned_collapse_count, self.lost_patience = 0, 0
                self.pid_yaw_collapse.reset()
                self.get_logger().info(f"检索到竖瓶：[{self.locked_collapse_cls}]，锁定实体进行冲撞。")
                self.current_state = STATE_ALIGN_COLLAPSE
            else:
                elapsed = time.time() - self.mode_empty_start_time
                cv2.putText(img, f"NO TARGET... SWITCH IN: {max(0, self.MODE_SWITCH_TIMEOUT - elapsed):.1f}s",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                if elapsed >= self.MODE_SWITCH_TIMEOUT:
                    self.get_logger().info("竖瓶区均空载，张爪重返底层相机追踪系统。")
                    self.send_gripper_goal(1, 0.5) # OPEN=1
                    self.mode_empty_start_time = time.time()
                    self.current_state = STATE_SCAN_GRAB

        # 状态 4：对准与撞击竖瓶
        elif self.current_state == STATE_ALIGN_COLLAPSE:
            cv2.line(img, (aim_x, 0), (aim_x, h), (255, 0, 0), 1)
            results = self.model_collapse(img, verbose=False)
            candidates = []
            
            for r in results:
                for box in r.boxes:
                    if self.model_collapse.names[int(box.cls[0])] == self.locked_collapse_cls:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        candidates.append(((x1 + x2) // 2, (y1 + y2) // 2, (x1, y1, x2, y2), self.locked_collapse_cls))

            target_box = None
            if candidates:
                if self.anchor_tx is None: best_cand = candidates[0]
                else:
                    candidates.sort(key=lambda item: math.hypot(item[0] - self.anchor_tx, item[1] - self.anchor_ty))
                    best_cand = candidates[0] if math.hypot(candidates[0][0] - self.anchor_tx, candidates[0][1] - self.anchor_ty) < self.MAX_TRACKING_DIST else None
                
                if best_cand:
                    target_box = best_cand[2]
                    self.anchor_tx, self.anchor_ty = best_cand[0], best_cand[1]
                    cv2.rectangle(img, (target_box[0], target_box[1]), (target_box[2], target_box[3]), (0, 255, 0), 3)

            if target_box is None:
                self.lost_patience += 1
                self.drive_chassis(0, 0, 0)
                if self.lost_patience > 50:
                    self.locked_collapse_cls, self.anchor_tx = None, None
                    
                    self.mode_empty_start_time = time.time()
                    self.current_state = STATE_SCAN_COLLAPSE
            else:
                self.lost_patience = 0
                err_x = ((target_box[0] + target_box[2]) // 2) - aim_x
                
                if abs(err_x) < self.DEADZONE_X_COLLAPSE:
                    self.aligned_collapse_count += 1
                    if self.aligned_collapse_count >= 5:
                        self.get_logger().info("方位锁定成功！切断动力进入撞击流。")
                        self.drive_chassis(0, 0, 0)
                        self.execute_collapse_pipeline()
                else:
                    self.aligned_collapse_count = 0
                    vz = max(-45, min(self.pid_yaw_collapse.compute(err_x), 45))
                    self.drive_chassis(0, 0, vz)

        cv2.imshow("External Impact View", img)
        cv2.waitKey(1)

    # -----------------------------------------------------------------
    # 异步时序动作流水线 (解耦延时动作)
    # -----------------------------------------------------------------
    def execute_grabbing_pipeline(self):
        """ 状态 2: 执行夹取流程 - 引入 0.5s 刹车消震缓冲 """
        self.action_in_progress = True
        # 再次发送绝对停止指令，确保轮子处于电机制动锁死状态
        self.drive_chassis(0, 0, 0) 
        self.get_logger().info("极速对准达成！底盘锁死刹车，额外静止稳住 0.5 秒...")
        
        # 🚀 新增步骤 0：创建 0.5 秒的一次性消震定时器，倒计时结束后再动臂
        self._timer_step0 = self.create_timer(0.5, self._grab_step_1, clock=self.get_clock())

    def _grab_step_1(self):
        # 销毁步骤 0 的缓冲定时器
        if hasattr(self, '_timer_step0') and self._timer_step0 is not None:
            self.destroy_timer(self._timer_step0)
            self._timer_step0 = None
            
        self.get_logger().info("消震完毕，机械臂精准下探...")
        # 1. 伸长手臂下探
        self.send_arm_goal(0.21, 0.0) 
        # 创建等待手臂伸位的定时器
        self._timer_step2 = self.create_timer(1.5, self._grab_step_2, clock=self.get_clock())

    def _grab_step_2(self):
        if hasattr(self, '_timer_step2') and self._timer_step2 is not None:
            self.destroy_timer(self._timer_step2)
            self._timer_step2 = None
            
        # 2. 合拢夹取
        self.send_gripper_goal(2, 0.5) # CLOSE=2
        self._timer_step3 = self.create_timer(2.0, self._grab_step_3, clock=self.get_clock())

    def _grab_step_3(self):
        if hasattr(self, '_timer_step3') and self._timer_step3 is not None:
            self.destroy_timer(self._timer_step3)
            self._timer_step3 = None
            
        # 3. 提臂复归位
        self.send_arm_goal(0.16, 0.10)
        self._timer_step4 = self.create_timer(1.5, self._grab_step_4, clock=self.get_clock())

    def _grab_step_4(self):
        if hasattr(self, '_timer_step4') and self._timer_step4 is not None:
            self.destroy_timer(self._timer_step4)
            self._timer_step4 = None
            
        # 4. 松手释放
        self.send_gripper_goal(1, 0.5) # OPEN=1
        self._timer_finish = self.create_timer(1.0, self._grab_finish, clock=self.get_clock())

    def _grab_finish(self):
        if hasattr(self, '_timer_finish') and self._timer_finish is not None:
            self.destroy_timer(self._timer_finish)
            self._timer_finish = None
            
        self.get_logger().info(f"对象 [{self.locked_grab_cls}] 处理完毕，重置队列...")
        self.locked_grab_cls, self.anchor_tx, self.anchor_ty = None, None, None
        self.mode_empty_start_time = time.time()
        self.action_in_progress = False
        self.current_state = STATE_SCAN_GRAB


def main(args=None):
    rclpy.init(args=args)
    node = RobomasterROSController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.drive_chassis(0,0,0)
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
