import math
import threading
import time
import cv2
import numpy as np
from robomaster import robot
from ultralytics import YOLO


# =================================================================
# 1. 基础类定义：USB 摄像头读取线程
# =================================================================
class FastCameraStream:

    def __init__(self, src=0, width=1280, height=720, fps=30):
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        self.cap.set(
            cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G")
        )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        self.thread = threading.Thread(target=self._update, args=())
        self.thread.daemon = True
        self.thread.start()

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()


current_tof_dist_mm = None


def tof_distance_callback(distance_data):
    global current_tof_dist_mm
    if len(distance_data) >= 1:
        current_tof_dist_mm = distance_data[0]


# =================================================================
# 2. 控制器定义：常规 PID 与 工业级 PID
# =================================================================
class PID:

    def __init__(self, kp, ki, kd, setpoint=0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.prev_error = 0
        self.integral = 0
        self.last_time = time.time()

    def reset(self):
        self.prev_error = 0
        self.integral = 0
        self.last_time = time.time()

    def compute(self, measurement):
        now = time.time()
        dt = now - self.last_time
        if dt <= 0:
            dt = 0.03
        error = self.setpoint - measurement
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        self.integral = max(-5, min(self.integral, 5))
        output = (
            (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        )
        self.prev_error = error
        self.last_time = now
        return output


class PIDController:

    def __init__(self, kp, ki, kd, min_out, max_out):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_out = min_out
        self.max_out = max_out
        self.integral = 0.0
        self.prev_err = 0.0
        self.prev_time = time.time()

    def reset(self):
        self.integral = 0.0
        self.prev_err = 0.0
        self.prev_time = time.time()

    def compute(self, err):
        now = time.time()
        dt = now - self.prev_time
        if dt <= 0.0 or dt > 0.5:
            dt = 0.03
        p_out = self.kp * err
        self.integral += err * dt
        i_limit = self.max_out * 0.5
        if self.ki > 0:
            self.integral = max(
                -i_limit / self.ki, min(i_limit / self.ki, self.integral)
            )
        i_out = self.ki * self.integral
        d_err = (err - self.prev_err) / dt
        d_out = self.kd * d_err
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
        return 0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    y_coords, x_coords = np.nonzero(edges)
    if len(x_coords) < 20:
        return 0
    pts = np.empty((len(x_coords), 2), dtype=np.float64)
    pts[:, 0] = x_coords
    pts[:, 1] = y_coords
    mean, eigenvectors, _ = cv2.PCACompute2(pts, np.empty((0)))
    dx, dy = eigenvectors[0, 0], eigenvectors[0, 1]
    center_x, center_y = int(mean[0, 0] + x1_c), int(mean[0, 1] + y1_c)
    p2_x, p2_y = int(center_x + dx * 60), int(center_y + dy * 60)
    cv2.line(img, (center_x, center_y), (p2_x, p2_y), (255, 0, 255), 3)
    angle = math.degrees(math.atan2(dy, dx))
    if angle < 0:
        angle += 180
    return 90 - angle


# =================================================================
# 3. 极速无缝切换状态机枚举定义
# =================================================================
STATE_SCAN_GRAB = 0
STATE_ALIGN_GRAB = 1
STATE_GRABBING = 2
STATE_SCAN_COLLAPSE = 3
STATE_ALIGN_COLLAPSE = 4


def main():
    # 1. 初始化模型
    model_collapse = YOLO("./best.pt")
    model_grab = YOLO("./best_ping.pt")
    TALL_GROUP = {"asamu", "kele-bottle", "kuang", "tea", "xuebi-bottle"}
    GRAB_CLASSES = {
        "asamu",
        "kele-bottle",
        "kele-metal",
        "kuang",
        "mozhua",
        "tea",
        "xuebi-bottle",
        "xuebi-metal",
    }

    # 2. 初始化机器人
    ep_robot = robot.Robot()
    ep_robot.initialize(conn_type="rndis")
    ep_chassis = ep_robot.chassis
    ep_arm = ep_robot.robotic_arm
    ep_gripper = ep_robot.gripper
    ep_camera = ep_robot.camera
    ep_sensor = ep_robot.sensor
    ep_sensor.sub_distance(freq=50, callback=tof_distance_callback)

    # 3. 视频流常开
    cam_usb = FastCameraStream(src=0)
    ep_camera.start_video_stream(display=False)

    # 4. PID 参数保留
    pid_yaw_collapse = PID(kp=0.12, ki=0.01, kd=0.005)
    DEADZONE_X_COLLAPSE = 20
    pid_x_grab = PIDController(
        kp=0.002, ki=0.0002, kd=0.0005, min_out=0.015, max_out=0.1
    )
    pid_y_grab = PIDController(
        kp=0.002, ki=0.0002, kd=0.0005, min_out=0.015, max_out=0.1
    )
    pid_z_grab = PIDController(kp=0.5, ki=0.05, kd=0.5, min_out=1.5, max_out=25.0)

    # 5. 状态机控制变量
    current_state = STATE_SCAN_GRAB
    aligned_grab_count = 0

    # 🎯 铁血牢记的极速门槛（严格设为 1）
    REQUIRED_ALIGNED_FRAMES = 2

    smooth_tx = None
    smooth_ty = None
    smooth_angle = None
    ALPHA = 0.25
    z_locked = False
    lost_patience = 0

    # 专属类别锁
    locked_grab_cls = None
    locked_collapse_cls = None

    # 🎯 终极防串框补丁：新增帧间实体锚点记忆坐标与搜索半径
    anchor_tx, anchor_ty = None, None
    MAX_TRACKING_DIST = 150  # 像素跳动容忍半径

    # 🚀 新增：模式切换计时器锚点与等待阈值（秒）
    mode_empty_start_time = time.time()
    MODE_SWITCH_TIMEOUT = 5.0

    # 初始复位：打开爪子
    ep_arm.moveto(x=160, y=100).wait_for_completed()
    ep_gripper.open(power=50)
    time.sleep(1)

    print(
        "\n>>> 终极时序锚定防抖流启动！支持多目标依次处理 + 彻底杜绝同类跳框 <<<"
    )

    try:
        while True:
            # =================================================================
            # 状态 0: 极速扫描躺瓶 (最小转向原则确定优先级)
            # =================================================================
            if current_state == STATE_SCAN_GRAB:
                ep_chassis.drive_speed(x=0, y=0, z=0)
                img = ep_camera.read_cv2_image(strategy="newest")
                if img is None:
                    continue

                h, w, _ = img.shape
                aim_x = w // 2

                results = model_grab(img, verbose=False)
                candidates = []

                for r in results:
                    for box in r.boxes:
                        cls_name = model_grab.names[int(box.cls[0])]
                        if cls_name in GRAB_CLASSES:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            tx = (x1 + x2) // 2
                            ty = (y1 + y2) // 2
                            err_x = abs(tx - aim_x)
                            candidates.append(
                                (
                                    err_x,
                                    cls_name,
                                    tx,
                                    ty,
                                    (x1, y1, x2, y2),
                                )
                            )

                if len(candidates) > 0:
                    candidates.sort(key=lambda item: item[0])  # 最小转向排序

                    best_target = candidates[0]
                    locked_grab_cls = best_target[1]  # 铁血锁定类别

                    print(
                        f"\n>>> 躺瓶队列剩余 {len(candidates)} 个：锁定类别 [{locked_grab_cls}]，建立初始实体锚点..."
                    )

                    # 建立初始坐标与锚点记忆
                    smooth_tx, smooth_ty = best_target[2], best_target[3]
                    smooth_angle = get_bottle_angle_and_draw(
                        img, *best_target[4]
                    )
                    
                    # 🎯 第一次进入对准时，将初始目标位置记录为实体锚点
                    anchor_tx, anchor_ty = smooth_tx, smooth_ty

                    aligned_grab_count = 0
                    lost_patience = 0
                    z_locked = False
                    pid_x_grab.reset()
                    pid_y_grab.reset()
                    pid_z_grab.reset()
                    current_state = STATE_ALIGN_GRAB
                else:
                    # 🚀 判断当前视角的持续空置时间是否超过 5 秒
                    elapsed_time = time.time() - mode_empty_start_time
                    
                    # 在画面上实时显示倒计时，方便调试观察
                    cv2.putText(
                        img,
                        f"NO TARGET... SWITCH IN: {max(0, MODE_SWITCH_TIMEOUT - elapsed_time):.1f}s",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 165, 255),
                        2,
                    )

                    if elapsed_time >= MODE_SWITCH_TIMEOUT:
                        print(">>> 躺瓶扫描 5s 均未检测到目标！合并机械爪，切换搜索竖瓶。")
                        ep_gripper.close(power=50)
                        time.sleep(0.5)  # 给予合爪机械动作执行时间
                        mode_empty_start_time = time.time()  # 重置下一个模式的计时器
                        current_state = STATE_SCAN_COLLAPSE

                cv2.imshow("Dual Camera System", img)
                cv2.waitKey(1)

            # =================================================================
            # 状态 1: 对准躺瓶 (时序欧氏距离锚定锁，彻底屏蔽旁边的同类瓶子)
            # =================================================================
            elif current_state == STATE_ALIGN_GRAB:
                img = ep_camera.read_cv2_image(strategy="newest")
                if img is None:
                    continue

                h, w, _ = img.shape
                aim_x = w // 2
                aim_y = h // 2 - 20
                cv2.drawMarker(
                    img, (aim_x, aim_y), (255, 0, 0), cv2.MARKER_CROSS, 20, 2
                )

                results = model_grab(img, verbose=False)
                candidates = []

                # 搜集所有同类目标
                for r in results:
                    for box in r.boxes:
                        cls_name = model_grab.names[int(box.cls[0])]
                        if cls_name == locked_grab_cls:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            tx = (x1 + x2) // 2
                            ty = (y1 + y2) // 2
                            candidates.append((tx, ty, (x1, y1, x2, y2), cls_name))

                target_box = None

                if len(candidates) > 0:
                    # 🎯 核心防串框分流：基于上一帧记忆坐标寻找欧氏距离最近的实体
                    if anchor_tx is None or anchor_ty is None:
                        candidates.sort(key=lambda item: abs(item[0] - aim_x))
                        best_candidate = candidates[0]
                    else:
                        # 计算距上一帧物理位置距离，死锁该独立实体
                        candidates.sort(key=lambda item: math.hypot(item[0] - anchor_tx, item[1] - anchor_ty))
                        closest_candidate = candidates[0]
                        dist_to_anchor = math.hypot(closest_candidate[0] - anchor_tx, closest_candidate[1] - anchor_ty)
                        
                        # 在安全容忍半径内才认为是同一实体，防止极速大甩头导致误认
                        if dist_to_anchor < MAX_TRACKING_DIST:
                            best_candidate = closest_candidate
                        else:
                            best_candidate = None

                    if best_candidate is not None:
                        target_box = best_candidate[2]
                        cls_name = best_candidate[3]

                        # 🎯 实时刷新锚点坐标记忆
                        anchor_tx = best_candidate[0]
                        anchor_ty = best_candidate[1]

                        x1, y1, x2, y2 = target_box
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        # 画出橙色实体追踪保护圈
                        cv2.circle(img, (int(anchor_tx), int(anchor_ty)), MAX_TRACKING_DIST, (0, 165, 255), 2)
                        cv2.putText(
                            img,
                            f"TEMPORAL LOCK: {cls_name}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                        )

                if target_box is None:
                    lost_patience += 1
                    ep_chassis.drive_speed(0, 0, 0)
                    cv2.putText(
                        img,
                        f"WAITING ENTITY... ({lost_patience}/50)",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                    if lost_patience > 50:
                        print(">>> 实体连续丢失超时，释放锁重置排查...")
                        locked_grab_cls = None
                        anchor_tx, anchor_ty = None, None  # 彻底清除锚点记忆
                        mode_empty_start_time = time.time() # 返回扫描态前刷新计时器
                        current_state = STATE_SCAN_GRAB
                else:
                    lost_patience = 0
                    x1, y1, x2, y2 = target_box
                    tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
                    raw_angle = get_bottle_angle_and_draw(img, x1, y1, x2, y2)

                    smooth_tx = ALPHA * tx + (1 - ALPHA) * smooth_tx
                    smooth_ty = ALPHA * ty + (1 - ALPHA) * smooth_ty
                    smooth_angle = ALPHA * raw_angle + (1 - ALPHA) * smooth_angle

                    cv2.circle(
                        img,
                        (int(smooth_tx), int(smooth_ty)),
                        6,
                        (0, 255, 255),
                        -1,
                    )
                    cv2.line(
                        img,
                        (aim_x, aim_y),
                        (int(smooth_tx), int(smooth_ty)),
                        (0, 255, 255),
                        1,
                    )

                    err_x = smooth_tx - aim_x
                    err_y = smooth_ty - aim_y

                    if z_locked:
                        if abs(smooth_angle) > 8:
                            z_locked = False
                    else:
                        if abs(smooth_angle) < 5:
                            z_locked = True

                    aligned_xy = abs(err_x) < 15 and abs(err_y) < 15
                    aligned_z = z_locked

                    if aligned_xy and aligned_z:
                        aligned_grab_count += 1
                        cv2.putText(
                            img,
                            f"STABILIZING: {aligned_grab_count}/{REQUIRED_ALIGNED_FRAMES}",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 255),
                            3,
                        )

                        # 🎯 1帧极速响应触发！
                        if aligned_grab_count >= REQUIRED_ALIGNED_FRAMES:
                            print(
                                f"\n>>> [{locked_grab_cls}] 极速对准成功！刹车消震 0.5 秒准备伸爪..."
                            )
                            ep_chassis.drive_speed(0, 0, 0)
                            time.sleep(0.5)
                            current_state = STATE_GRABBING
                    else:
                        aligned_grab_count = 0
                        vx = pid_x_grab.compute(-err_y)
                        vy = pid_y_grab.compute(err_x)
                        vz = -pid_z_grab.compute(smooth_angle) if not z_locked else 0
                        ep_chassis.drive_speed(x=vx, y=vy, z=vz)

                cv2.imshow("Dual Camera System", img)
                cv2.waitKey(1)

            # =================================================================
            # 状态 2: 抓取流水线 (重置全量锁与记忆)
            # =================================================================
            elif current_state == STATE_GRABBING:
                ep_chassis.drive_speed(0, 0, 0)
                print(f">>> 执行夹取流水线...")
                ep_arm.moveto(x=210, y=0).wait_for_completed()
                ep_gripper.close(power=50)
                time.sleep(2)
                ep_arm.moveto(x=160, y=100).wait_for_completed()
                ep_gripper.open(power=50)
                time.sleep(1)

                print(
                    f">>> 目标 [{locked_grab_cls}] 清理完毕！重置记忆锚点，排查剩余躺瓶。\n"
                )
                locked_grab_cls = None
                anchor_tx, anchor_ty = None, None  # 🎯 清空锚点记忆，备战下一个目标
                mode_empty_start_time = time.time() # 流水线结束返回扫描态时重新计时
                current_state = STATE_SCAN_GRAB

            # =================================================================
            # 状态 3: 扫描竖瓶 (同样采用最小转向确定优先类)
            # =================================================================
            elif current_state == STATE_SCAN_COLLAPSE:
                ep_chassis.drive_speed(0, 0, 0)
                img = cam_usb.read()
                if img is None:
                    continue

                h, w = img.shape[:2]
                aim_x = w // 2

                results = model_collapse(img, verbose=False)
                candidates = []

                for r in results:
                    for box in r.boxes:
                        cls_name = model_collapse.names[int(box.cls[0])]
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        tx = (x1 + x2) // 2
                        ty = (y1 + y2) // 2
                        err_x = abs(tx - aim_x)
                        candidates.append(
                            (err_x, cls_name, tx, ty, (x1, y1, x2, y2))
                        )

                if len(candidates) > 0:
                    candidates.sort(key=lambda item: item[0])
                    best_target = candidates[0]
                    locked_collapse_cls = best_target[1]

                    print(
                        f"\n>>> 发现竖瓶！锁定偏角最小类别 [{locked_collapse_cls}]，建立锚点准备冲撞。"
                    )
                    
                    # 建立初始竖瓶锚点
                    anchor_tx, anchor_ty = best_target[2], best_target[3]

                    aligned_collapse_count = 0
                    lost_patience = 0
                    pid_yaw_collapse.reset()
                    current_state = STATE_ALIGN_COLLAPSE
                else:
                    # 🚀 判断当前竖瓶扫描视角的持续空置时间是否超过 5 秒
                    elapsed_time = time.time() - mode_empty_start_time
                    
                    # 同样在画面显示倒计时
                    cv2.putText(
                        img,
                        f"NO TARGET... SWITCH IN: {max(0, MODE_SWITCH_TIMEOUT - elapsed_time):.1f}s",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 165, 255),
                        2,
                    )

                    if elapsed_time >= MODE_SWITCH_TIMEOUT:
                        print(">>> 竖瓶扫描 5s 均未检测到目标！展开机械爪，切换搜索躺瓶。")
                        ep_gripper.open(power=50)
                        time.sleep(0.5)  # 给予张爪动作执行缓冲时间
                        mode_empty_start_time = time.time()  # 重置计时器
                        current_state = STATE_SCAN_GRAB

                cv2.imshow("Dual Camera System", img)
                cv2.waitKey(1)

            # =================================================================
            # 状态 4: 对准与撞击竖瓶 (同样实装时间锚定锁防跳框)
            # =================================================================
            elif current_state == STATE_ALIGN_COLLAPSE:
                img = cam_usb.read()
                if img is None:
                    continue

                h, w = img.shape[:2]
                aim_x = w // 2
                cv2.line(img, (aim_x, 0), (aim_x, h), (255, 0, 0), 1)

                results = model_collapse(img, verbose=False)
                candidates = []

                for r in results:
                    for box in r.boxes:
                        cls_name = model_collapse.names[int(box.cls[0])]
                        if cls_name == locked_collapse_cls:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            tx = (x1 + x2) // 2
                            ty = (y1 + y2) // 2
                            candidates.append((tx, ty, (x1, y1, x2, y2), cls_name))

                target_box = None

                if len(candidates) > 0:
                    if anchor_tx is None or anchor_ty is None:
                        candidates.sort(key=lambda item: abs(item[0] - aim_x))
                        best_candidate = candidates[0]
                    else:
                        # 🎯 竖瓶同样依靠时序欧氏距离死锁单个物理实体
                        candidates.sort(key=lambda item: math.hypot(item[0] - anchor_tx, item[1] - anchor_ty))
                        closest_candidate = candidates[0]
                        dist_to_anchor = math.hypot(closest_candidate[0] - anchor_tx, closest_candidate[1] - anchor_ty)
                        
                        if dist_to_anchor < MAX_TRACKING_DIST:
                            best_candidate = closest_candidate
                        else:
                            best_candidate = None

                    if best_candidate is not None:
                        target_box = best_candidate[2]
                        cls_name = best_candidate[3]
                        
                        anchor_tx = best_candidate[0]
                        anchor_ty = best_candidate[1]

                        x1, y1, x2, y2 = target_box
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.circle(img, (int(anchor_tx), int(anchor_ty)), MAX_TRACKING_DIST, (0, 165, 255), 2)
                        cv2.putText(
                            img,
                            f"TEMPORAL LOCK: {cls_name}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                        )

                if target_box is None:
                    lost_patience += 1
                    ep_chassis.drive_speed(0, 0, 0)
                    cv2.putText(
                        img,
                        f"WAITING ENTITY... ({lost_patience}/50)",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                    if lost_patience > 50:
                        locked_collapse_cls = None
                        anchor_tx, anchor_ty = None, None
                        ep_gripper.open(power=50)
                        mode_empty_start_time = time.time() # 超时退回扫描态重新计时
                        current_state = STATE_SCAN_COLLAPSE
                else:
                    lost_patience = 0
                    x1, y1, x2, y2 = target_box
                    tx = (x1 + x2) // 2
                    err_x = tx - aim_x

                    if abs(err_x) < DEADZONE_X_COLLAPSE:
                        aligned_collapse_count += 1
                        cv2.putText(
                            img,
                            f"STABILIZING: {aligned_collapse_count}/10",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 255),
                            3,
                        )

                        if aligned_collapse_count >= 5:
                            print(
                                f"\n>>> [{locked_collapse_cls}] 偏角锁定！切断动力消震 0.5 秒准备撞击..."
                            )
                            ep_chassis.drive_speed(0, 0, 0)
                            time.sleep(0.5)

                            target_arm_y = (
                                150
                                if locked_collapse_cls in TALL_GROUP
                                else 70
                            )
                            ep_arm.moveto(
                                x=160, y=target_arm_y
                            ).wait_for_completed()
                            time.sleep(0.5)
                            print(">>> 收拢机械爪，形成稳固撞击面...")
                            ep_gripper.close(power=50)
                            time.sleep(0.5)  # 等待夹爪完全闭合

                            dist = (
                                current_tof_dist_mm
                                if current_tof_dist_mm
                                else 300
                            )
                            ep_chassis.move(
                                x=(dist + 10) / 1000.0,
                                y=0,
                                z=0,
                                xy_speed=0.6,
                            ).wait_for_completed()

                            print(
                                f">>> 成功撞倒 [{locked_collapse_cls}]！立刻松爪，秒切抓取被撞倒的瓶子。"
                            )
                            ep_gripper.open(power=50)
                            time.sleep(0.5)

                            locked_collapse_cls = None
                            anchor_tx, anchor_ty = None, None  # 🎯 撞击完毕彻底清空锚点记忆
                            mode_empty_start_time = time.time() # 撞倒后切入躺瓶扫描态重新计时
                            current_state = STATE_SCAN_GRAB
                    else:
                        aligned_collapse_count = 0
                        vz = max(
                            -45, min(pid_yaw_collapse.compute(err_x) * -1, 45)
                        )
                        ep_chassis.drive_speed(x=0, y=0, z=vz)

                cv2.imshow("Dual Camera System", img)
                cv2.waitKey(1)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        ep_chassis.drive_speed(0, 0, 0)
        cam_usb.stop()
        ep_camera.stop_video_stream()
        cv2.destroyAllWindows()
        ep_robot.close()


if __name__ == "__main__":
    main()
