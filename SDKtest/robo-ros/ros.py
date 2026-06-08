#!/usr/bin/env python3
import math
import time
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from cv_bridge import CvBridge


from sensor_msgs.msg import Image, Range           # Image 和 Range 属于 sensor_msgs
from geometry_msgs.msg import Twist               # Twist 必须从 geometry_msgs 导入

from robomaster_msgs.action import MoveArm, GripperControl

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
    
    # 1. 巧妙利用 atan2(dx, dy) 直接获取与 Y 轴（垂直方向）的夹角
    angle = math.degrees(math.atan2(dx, dy))
    
    # 2. 将角度归一化到 -90 到 90 度之间。0度代表完美垂直。
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
        
    # 3. 核心修复：加负号反转极性！让机器人收敛到垂直而不是水平
    return -angle


# 状态机定义
STATE_SCAN_ALL = 0
STATE_ALIGN_GRAB = 1
STATE_GRABBING = 2
STATE_ALIGN_COLLAPSE = 3


class RobomasterROSController(Node):
    def __init__(self):
        super().__init__('robomaster_main_controller')
        self.bridge = CvBridge()
        
        # 1. 订阅双相机流
        self.sub_internal_cam = self.create_subscription(Image, '/camera/image_color', self.internal_cam_cb, 1)
        self.sub_external_cam = self.create_subscription(Image, '/external_cam/image', self.external_cam_cb, 1)
        
        # 🚀 新增：订阅 ToF 红外测距话题
        self.sub_tof = self.create_subscription(Range, '/range_0', self.tof_cb, 10)
        self.current_tof_dist_mm = 300 # 初始预设距离
        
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
        
        # 6. 控制变量
        self.current_state = STATE_SCAN_ALL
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
        self.pid_z_grab = PIDController(kp=0.5, ki=0.05, kd=0.05, min_out=1.5, max_out=25.0)

        # 锁
        self.action_in_progress = False
        self.is_inferencing = False

        self.get_logger().info("等待 ROS 2 动作服务器连接中...")
        
        if not self.arm_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("无法连接到机械臂动作服务器")
            
        if not self.gripper_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("无法连接到机械爪动作服务器")
            
        # 初始复位：打开爪子
        self.send_arm_goal(0.16, 0.10)
        self.send_gripper_goal(1, 0.5) 
        time.sleep(1.0)
        self.get_logger().info("\n>>> 全时并发监控与物理红外测距已就绪！ <<<")

    # 🚀 新增：ToF 回调函数，处理传感器数据
    def tof_cb(self, msg):
        # 传感器返回 range 为米(m)，将其转换为毫米(mm)
        if msg.range < msg.max_range:
            self.current_tof_dist_mm = int(msg.range * 1000.0)
        else:
            self.current_tof_dist_mm = 300 # 超出范围时默认 300mm

    def drive_chassis(self, vx=0.0, vy=0.0, vz=0.0):
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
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

    def internal_cam_cb(self, msg):
        if self.action_in_progress or self.is_inferencing: return
        if self.current_state not in [STATE_SCAN_ALL, STATE_ALIGN_GRAB]: return
            
        self.is_inferencing = True
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            h, w, _ = img.shape
            aim_x = w // 2

            if self.current_state == STATE_SCAN_ALL:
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
                    self.get_logger().info(f"锁定躺瓶：开始对准。")
                    self.current_state = STATE_ALIGN_GRAB
                else:
                    cv2.putText(img, "SCANNING...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            elif self.current_state == STATE_ALIGN_GRAB:
                aim_y = h // 2 - 20
                results = self.model_grab(img, verbose=False)
                candidates = []
                for r in results:
                    for box in r.boxes:
                        if self.model_grab.names[int(box.cls[0])] == self.locked_grab_cls:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            candidates.append(((x1 + x2) // 2, (y1 + y2) // 2, (x1, y1, x2, y2), self.locked_grab_cls))

                target_box = None
                if candidates:
                    candidates.sort(key=lambda item: math.hypot(item[0] - self.anchor_tx, item[1] - self.anchor_ty))
                    if math.hypot(candidates[0][0] - self.anchor_tx, candidates[0][1] - self.anchor_ty) < self.MAX_TRACKING_DIST:
                        target_box = candidates[0][2]
                        self.anchor_tx, self.anchor_ty = candidates[0][0], candidates[0][1]

                if target_box is None:
                    self.lost_patience += 1
                    self.drive_chassis(0, 0, 0)
                    if self.lost_patience > 50:
                        self.current_state = STATE_SCAN_ALL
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

                    if abs(err_x) < 15 and abs(err_y) < 15 and self.z_locked:
                        self.aligned_grab_count += 1
                        if self.aligned_grab_count >= self.REQUIRED_ALIGNED_FRAMES:
                            self.drive_chassis(0, 0, 0)
                            self.current_state = STATE_GRABBING
                            self.execute_grabbing_pipeline()
                    else:
                        self.aligned_grab_count = 0
                        vx = self.pid_x_grab.compute(-err_y)
                        vy = -self.pid_y_grab.compute(err_x)
                        vz = self.pid_z_grab.compute(self.smooth_angle) if not self.z_locked else 0
                        self.drive_chassis(vx, vy, vz)
            cv2.imshow("Internal Tracking View", img)
            cv2.waitKey(1)
        finally:
            self.is_inferencing = False

    def external_cam_cb(self, msg):
        if self.action_in_progress or self.is_inferencing: return
        if self.current_state not in [STATE_SCAN_ALL, STATE_ALIGN_COLLAPSE]: return
            
        self.is_inferencing = True
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            h, w = img.shape[:2]
            aim_x = w // 2

            if self.current_state == STATE_SCAN_ALL:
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
                    
                    self.send_gripper_goal(2, 0.5)
                    self.get_logger().info(f"发现竖瓶：闭合爪子并等待 0.5s...")
                    self.action_in_progress = True
                    self._timer_prep_collapse = self.create_timer(0.5, self._start_align_collapse, clock=self.get_clock())
                else:
                    cv2.putText(img, "SCANNING...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

            elif self.current_state == STATE_ALIGN_COLLAPSE:
                results = self.model_collapse(img, verbose=False)
                candidates = []
                for r in results:
                    for box in r.boxes:
                        if self.model_collapse.names[int(box.cls[0])] == self.locked_collapse_cls:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            candidates.append(((x1 + x2) // 2, (y1 + y2) // 2, (x1, y1, x2, y2)))
                
                target_box = None
                if candidates:
                    candidates.sort(key=lambda item: math.hypot(item[0] - self.anchor_tx, item[1] - self.anchor_ty))
                    if math.hypot(candidates[0][0] - self.anchor_tx, candidates[0][1] - self.anchor_ty) < self.MAX_TRACKING_DIST:
                        target_box = candidates[0][2]
                        self.anchor_tx, self.anchor_ty = candidates[0][0], candidates[0][1]

                if target_box is None:
                    self.lost_patience += 1
                    self.drive_chassis(0, 0, 0)
                    if self.lost_patience > 50:
                        self.current_state = STATE_SCAN_ALL
                else:
                    self.lost_patience = 0
                    err_x = ((target_box[0] + target_box[2]) // 2) - aim_x
                    if abs(err_x) < self.DEADZONE_X_COLLAPSE:
                        self.aligned_collapse_count += 1
                        if self.aligned_collapse_count >= 5:
                            self.drive_chassis(0, 0, 0)
                            self.execute_collapse_pipeline()
                    else:
                        self.aligned_collapse_count = 0
                        vz = max(-45.0, min(self.pid_yaw_collapse.compute(err_x), 45.0))
                        self.drive_chassis(0, 0, vz)
            cv2.imshow("External Impact View", img)
            cv2.waitKey(1)
        finally:
            self.is_inferencing = False

    def _start_align_collapse(self):
        if hasattr(self, '_timer_prep_collapse') and self._timer_prep_collapse is not None:
            self.destroy_timer(self._timer_prep_collapse)
            self._timer_prep_collapse = None
        self.action_in_progress = False
        self.current_state = STATE_ALIGN_COLLAPSE

    def execute_grabbing_pipeline(self):
        self.action_in_progress = True
        self.drive_chassis(0, 0, 0) 
        self._timer_step0 = self.create_timer(0.5, self._grab_step_1, clock=self.get_clock())

    def _grab_step_1(self):
        if hasattr(self, '_timer_step0') and self._timer_step0 is not None:
            self.destroy_timer(self._timer_step0)
            self._timer_step0 = None
        self.send_arm_goal(0.21, 0.0) 
        self._timer_step2 = self.create_timer(1.5, self._grab_step_2, clock=self.get_clock())

    def _grab_step_2(self):
        if hasattr(self, '_timer_step2') and self._timer_step2 is not None:
            self.destroy_timer(self._timer_step2)
            self._timer_step2 = None
        self.send_gripper_goal(2, 0.5)
        self._timer_step3 = self.create_timer(2.0, self._grab_step_3, clock=self.get_clock())

    def _grab_step_3(self):
        if hasattr(self, '_timer_step3') and self._timer_step3 is not None:
            self.destroy_timer(self._timer_step3)
            self._timer_step3 = None
        self.send_arm_goal(0.16, 0.10)
        self._timer_step4 = self.create_timer(1.5, self._grab_step_4, clock=self.get_clock())

    def _grab_step_4(self):
        if hasattr(self, '_timer_step4') and self._timer_step4 is not None:
            self.destroy_timer(self._timer_step4)
            self._timer_step4 = None
        self.send_gripper_goal(1, 0.5)
        self._timer_finish = self.create_timer(1.0, self._grab_finish, clock=self.get_clock())

    def _grab_finish(self):
        if hasattr(self, '_timer_finish') and self._timer_finish is not None:
            self.destroy_timer(self._timer_finish)
            self._timer_finish = None
        self.send_gripper_goal(1, 0.5)
        self.action_in_progress = True
        self._timer_return_all = self.create_timer(0.5, self._reset_to_scan_all, clock=self.get_clock())

    def execute_collapse_pipeline(self):
        self.action_in_progress = True
        target_z = 0.15 if self.locked_collapse_cls in self.TALL_GROUP else 0.07
        self.send_arm_goal(0.16, target_z)
        self._timer_c2 = self.create_timer(1.0, self._collapse_step_2, clock=self.get_clock())

    def _collapse_step_2(self):
        if hasattr(self, '_timer_c2') and self._timer_c2 is not None:
            self.destroy_timer(self._timer_c2)
            self._timer_c2 = None
        self._timer_c3 = self.create_timer(1.0, self._collapse_step_3, clock=self.get_clock())

    # 🚀 重点修改：集成物理红外测距动态计算冲撞时间
    def _collapse_step_3(self):
        if hasattr(self, '_timer_c3') and self._timer_c3 is not None:
            self.destroy_timer(self._timer_c3)
            self._timer_c3 = None
            
        # 使用物理 ToF 距离计算精确的前进时间
        dist_mm = self.current_tof_dist_mm if self.current_tof_dist_mm else 300
        # 运动学计算：位移 / 速度 = 时间。增加 50mm 缓冲区确保撞倒
        target_distance_m = (dist_mm - 20) / 1000.0 
        speed = 0.3
        travel_time = target_distance_m / speed
        
        self.get_logger().info(f"红外测距锁定前方目标: {dist_mm}mm, 计算冲撞时间: {travel_time:.2f}s")
        self.drive_chassis(vx=speed, vy=0.0, vz=0.0)
        self._timer_c_finish = self.create_timer(travel_time, self._collapse_finish, clock=self.get_clock())

    def _collapse_finish(self):
        if hasattr(self, '_timer_c_finish') and self._timer_c_finish is not None:
            self.destroy_timer(self._timer_c_finish)
            self._timer_c_finish = None
        self.drive_chassis(0, 0, 0)
        # 🚀 新增：机械臂回正到初始位置 (x=0.16, z=0.10)
        self.send_arm_goal(0.16, 0.10)
        self.send_gripper_goal(1, 0.5)
        self.action_in_progress = True
        self._timer_return_all = self.create_timer(0.5, self._reset_to_scan_all, clock=self.get_clock())

    def _reset_to_scan_all(self):
        if hasattr(self, '_timer_return_all') and self._timer_return_all is not None:
            self.destroy_timer(self._timer_return_all)
            self._timer_return_all = None
        self.locked_grab_cls = None
        self.locked_collapse_cls = None
        self.anchor_tx, self.anchor_ty = None, None
        self.action_in_progress = False
        self.current_state = STATE_SCAN_ALL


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
