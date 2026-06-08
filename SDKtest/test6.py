import math
import time
import cv2
import numpy as np
from robomaster import robot
from ultralytics import YOLO


# ----------------- 新增：工业级位置与姿态 PID 控制器 -----------------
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
        """重置控制器状态，防止历史积分积累导致猛烈弹跳"""
        self.integral = 0.0
        self.prev_err = 0.0
        self.prev_time = time.time()

    def compute(self, err):
        now = time.time()
        dt = now - self.prev_time
        # 防止卡顿或初次运行导致 dt 过大出现积分爆表
        if dt <= 0.0 or dt > 0.5:
            dt = 0.03

        # 1. 比例项 (P) - 基础驱动力
        p_out = self.kp * err

        # 2. 积分项 (I) - 克服静摩擦，带有抗积分饱和限幅 (Anti-windup)
        self.integral += err * dt
        i_limit = self.max_out * 0.5  # 积分最多贡献 50% 的最大输出
        if self.ki > 0:
            self.integral = max(
                -i_limit / self.ki, min(i_limit / self.ki, self.integral)
            )
        i_out = self.ki * self.integral

        # 3. 微分项 (D) - 基于误差变化趋势产生阻尼刹车，根治边缘抽搐
        d_err = (err - self.prev_err) / dt
        d_out = self.kd * d_err

        out = p_out + i_out + d_out

        self.prev_err = err
        self.prev_time = now

        # 4. 输出死区与限幅处理
        if abs(err) < 1e-2:
            return 0.0

        abs_out = abs(out)
        if abs_out < self.min_out:
            out = self.min_out if out > 0 else -self.min_out
        elif abs_out > self.max_out:
            out = self.max_out if out > 0 else -self.max_out

        return out


# ----------------- 核心视觉算法：计算瓶子倾斜角度 -----------------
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

    center_x = int(mean[0, 0] + x1_c)
    center_y = int(mean[0, 1] + y1_c)
    p2_x = int(center_x + dx * 60)
    p2_y = int(center_y + dy * 60)
    cv2.line(img, (center_x, center_y), (p2_x, p2_y), (255, 0, 255), 3)

    angle = math.degrees(math.atan2(dy, dx))
    if angle < 0:
        angle += 180

    err_angle = 90 - angle
    print("err_angle:", err_angle)
    return err_angle


def main():
    TARGET_CLASSES = {
        "asamu",
        "kele-bottle",
        "kele-metal",
        "kuang",
        "mozhua",
        "tea",
        "xuebi-bottle",
        "xuebi-metal",
    }
    model_path = "./best_ping.pt"
    print(f"正在加载 YOLO 模型: {model_path} ...")
    model = YOLO(model_path)

    ep_robot = robot.Robot()
    print("正在通过 RNDIS 连接机器人...")
    ep_robot.initialize(conn_type="rndis")
    print("连接成功！")

    ep_arm = ep_robot.robotic_arm
    ep_gripper = ep_robot.gripper
    ep_camera = ep_robot.camera
    ep_chassis = ep_robot.chassis

    # ================= 运动控制参数与 PID 实例化 =================
    TARGET_OFFSET_Y = -20
    TARGET_OFFSET_X = 0

    DEADZONE_XY = 15
    DEADZONE_Z = 5

    # ⚠️ 引入 PID 控制带来的最大红利：我们可以安全地压低硬性最低启动速度 (min_out)
    # 依靠 I 项积累推力克服摩擦，依靠 D 项精准阻尼刹车，彻底根治过冲抖动。
    pid_x = PIDController(
        kp=0.002, ki=0.0002, kd=0.0005, min_out=0.015, max_out=0.1
    )
    pid_y = PIDController(
        kp=0.002, ki=0.0002, kd=0.0005, min_out=0.015, max_out=0.1
    )
    # Z轴着重给予 D 项阻尼，确保最后阶段丝滑停下
    pid_z = PIDController(kp=0.5, ki=0.05, kd=0.5, min_out=1.5, max_out=25.0)
    # ==========================================================

    is_centering_mode = False
    aligned_frames_count = 0
    REQUIRED_ALIGNED_FRAMES = 1

    smooth_tx = None
    smooth_ty = None
    smooth_angle = None
    ALPHA = 0.25

    z_locked = False

    try:
        ep_arm.moveto(x=160, y=100).wait_for_completed()
        ep_gripper.open(power=50)
        time.sleep(1)

        print("正在开启视频流...")
        ep_camera.start_video_stream(display=False)

        while True:
            img = ep_camera.read_cv2_image(strategy="newest")
            if img is None:
                continue

            height, width, _ = img.shape
            aim_x = width // 2 + TARGET_OFFSET_X
            aim_y = height // 2 + TARGET_OFFSET_Y
            cv2.drawMarker(
                img, (aim_x, aim_y), (255, 0, 0), cv2.MARKER_CROSS, 20, 2
            )

            results = model(img, verbose=False)

            bottle_detected = False
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    if model.names[cls_id] in TARGET_CLASSES:
                        bottle_detected = True
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        raw_target_x = int((x1 + x2) / 2)
                        raw_target_y = int((y1 + y2) / 2)
                        raw_err_angle = get_bottle_angle_and_draw(
                            img, x1, y1, x2, y2
                        )

                        if smooth_tx is None:
                            smooth_tx = raw_target_x
                            smooth_ty = raw_target_y
                            smooth_angle = raw_err_angle
                        else:
                            smooth_tx = (
                                ALPHA * raw_target_x + (1 - ALPHA) * smooth_tx
                            )
                            smooth_ty = (
                                ALPHA * raw_target_y + (1 - ALPHA) * smooth_ty
                            )
                            smooth_angle = (
                                ALPHA * raw_err_angle
                                + (1 - ALPHA) * smooth_angle
                            )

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
                        break

            # ---------------- 底盘视觉伺服逻辑 (加入 PID 与防饱和重置) ----------------
            if is_centering_mode:
                if bottle_detected:
                    err_x = smooth_tx - aim_x
                    err_y = smooth_ty - aim_y
                    err_angle_use = smooth_angle

                    # 带有滞回门槛的 Z 轴逻辑保持不变
                    if z_locked:
                        if abs(err_angle_use) > DEADZONE_Z + 3.0:
                            z_locked = False
                    else:
                        if abs(err_angle_use) < DEADZONE_Z:
                            z_locked = True

                    aligned_xy = (
                        abs(err_x) < DEADZONE_XY and abs(err_y) < DEADZONE_XY
                    )
                    aligned_z = z_locked

                    if aligned_xy and aligned_z:
                        ep_chassis.drive_speed(x=0, y=0, z=0)
                        # 停稳期间持续重置所有积分器，防止静止状态下发生后台累积
                        pid_x.reset()
                        pid_y.reset()
                        pid_z.reset()

                        aligned_frames_count += 1
                        cv2.putText(
                            img,
                            f"STABILIZING: {aligned_frames_count}/{REQUIRED_ALIGNED_FRAMES}",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 255),
                            3,
                        )

                        if aligned_frames_count >= REQUIRED_ALIGNED_FRAMES:
                            print("\n>>> 目标已锁定且停稳！自动关闭校准模式。")
                            cv2.putText(
                                img,
                                "LOCKED & READY!",
                                (20, 80),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.2,
                                (0, 255, 0),
                                3,
                            )
                            is_centering_mode = False
                            z_locked = False
                            aligned_frames_count = 0
                    else:
                        aligned_frames_count = 0
                        vx, vy, vz = 0, 0, 0

                        CENTER_CORRIDOR = 35

                        is_near_center = (
                            abs(err_x) < CENTER_CORRIDOR
                            and abs(err_y) < CENTER_CORRIDOR
                        )

                        if is_near_center and not aligned_z:
                            # ==========================================================
                            # 终点微调阶段：依靠 PID 纯转 Z 轴，切断且重置 XY 平移
                            # ==========================================================
                            cv2.putText(
                                img,
                                "FINE TUNING: PID Z-ROTATION",
                                (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2,
                            )

                            vz = pid_z.compute(err_angle_use)
                            vz = -vz

                            vx = 0
                            vy = 0
                            # ⚠️ 关键细节：由于 XY 被强行切断，必须重置其 PID 防止后台积分暴走
                            pid_x.reset()
                            pid_y.reset()
                        else:
                            # ==========================================================
                            # 远距离回归阶段：分别计算对应有效轴的 PID 输出
                            # ==========================================================
                            if not aligned_z:
                                cv2.putText(
                                    img,
                                    "ALIGNING: PID ROTATING...",
                                    (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8,
                                    (0, 165, 255),
                                    2,
                                )
                                vz = pid_z.compute(err_angle_use)
                                vz = -vz
                            else:
                                cv2.putText(
                                    img,
                                    "ALIGNING: PID TRANSLATING...",
                                    (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8,
                                    (255, 100, 100),
                                    2,
                                )
                                vz = 0
                                pid_z.reset()  # Z 已达标，重置其积分

                            vx = pid_x.compute(-err_y)
                            vy = pid_y.compute(err_x)

                        ep_chassis.drive_speed(x=vx, y=vy, z=vz)
                else:
                    ep_chassis.drive_speed(x=0, y=0, z=0)
                    aligned_frames_count = 0
                    z_locked = False
                    smooth_tx, smooth_ty, smooth_angle = None, None, None
                    # 目标丢失时同步重置 PID
                    pid_x.reset()
                    pid_y.reset()
                    pid_z.reset()
                    cv2.putText(
                        img,
                        "TARGET LOST!",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
            else:
                ep_chassis.drive_speed(x=0, y=0, z=0)
                aligned_frames_count = 0
                z_locked = False
                smooth_tx, smooth_ty, smooth_angle = None, None, None
                # 手动模式下同步重置 PID
                pid_x.reset()
                pid_y.reset()
                pid_z.reset()
                cv2.putText(
                    img,
                    "MANUAL MODE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Bottle Detection & Tracking", img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                is_centering_mode = not is_centering_mode
                print(f">>> 自动校准 {'开启' if is_centering_mode else '关闭'}")
            elif key == ord("g"):
                ep_chassis.drive_speed(x=0, y=0, z=0)
                is_centering_mode = False
                print("\n>>> 开始执行抓取...")
                ep_arm.moveto(x=210, y=0).wait_for_completed()
                time.sleep(1)
                ep_gripper.close(power=50)
                time.sleep(2)
                ep_arm.moveto(x=190, y=100).wait_for_completed()
                time.sleep(2)
                ep_gripper.open(power=50)
                time.sleep(2)
                ep_arm.moveto(x=160, y=100).wait_for_completed()
                time.sleep(1)
                print(">>> 结束。\n")

    except Exception as e:
        print(f"运行发生错误: {e}")
    finally:
        ep_chassis.drive_speed(x=0, y=0, z=0)
        ep_camera.stop_video_stream()
        cv2.destroyAllWindows()
        ep_gripper.unsub_status()
        ep_robot.close()
        print("测试完成！")


if __name__ == "__main__":
    main()
