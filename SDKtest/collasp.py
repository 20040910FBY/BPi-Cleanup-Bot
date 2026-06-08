import time
import cv2
import numpy as np
import threading
from robomaster import robot
from ultralytics import YOLO

# =================================================================
# 1. PID 控制器类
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

    def compute(self, measurement):
        now = time.time()
        dt = now - self.last_time
        if dt <= 0: dt = 0.03 
        
        error = self.setpoint - measurement
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        
        # 积分限幅 (防止过冲)
        self.integral = max(-5, min(self.integral, 5))
        
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        
        self.prev_error = error
        self.last_time = now
        return output

# =================================================================
# 2. 视频流与传感器回调
# =================================================================
class FastCameraStream:
    def __init__(self, src=0, width=1280, height=720, fps=30):
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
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
            if ret: self.frame = frame

    def read(self): return self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()

current_tof_dist_mm = None
def tof_distance_callback(distance_data):
    global current_tof_dist_mm
    if len(distance_data) >= 1: current_tof_dist_mm = distance_data[0]

# =================================================================
# 3. 主程序
# =================================================================
def main():
    # 初始化模型与设备
    model = YOLO('./best.pt')
    cam = FastCameraStream(src=0)

    ep_robot = robot.Robot()
    ep_robot.initialize(conn_type="rndis")
    ep_chassis, ep_arm, ep_sensor = ep_robot.chassis, ep_robot.robotic_arm, ep_robot.sensor
    ep_sensor.sub_distance(freq=50, callback=tof_distance_callback)

    TALL_GROUP = {'asamu', 'kele-bottle', 'kuang', 'tea', 'xuebi-bottle'}
    
    # --- PID 初始化 ---
    # pid_yaw: 输入像素偏差，输出旋转速度 (度/秒)
    # 旋转比平移更敏感，Kp 不宜过大
    pid_yaw = PID(kp=0.12, ki=0.01, kd=0.005) 
    # pid_x: 用于前后距离补偿（可选，此处用于冲刺前的微调）
    pid_pitch = PID(kp=0.001, ki=0.0001, kd=0.00005)

    DEADZONE_X = 20  # 左右对准死区（像素）
    is_centering_mode = False
    aligned_count = 0

    try:
        # 初始姿态
        ep_arm.moveto(x=160, y=100).wait_for_completed()
        print(">>> 旋转对准系统已就绪，按 'c' 键开启对准")

        while True:
            img = cam.read()
            if img is None: continue
            
            h, w = img.shape[:2]
            aim_x, aim_y = w // 2, h // 2
            
            # 绘制中心参考线
            cv2.line(img, (aim_x, 0), (aim_x, h), (255, 0, 0), 1)
            cv2.drawMarker(img, (aim_x, aim_y), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

            results = model(img, verbose=False)
            target_info = None

            for r in results:
                for box in r.boxes:
                    cls_name = model.names[int(box.cls[0])]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    tx, ty = (x1 + x2) // 2, (y1 + y2) // 2
                    target_info = (cls_name, tx, ty)
                    
                    # 绘制识别框
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, f"{cls_name}", (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    break # 仅锁定第一个目标

            if is_centering_mode and target_info:
                cls_name, tx, ty = target_info
                
                # 计算 X 轴偏差 (用于旋转)
                err_x = tx - aim_x 
                
                # 检查是否进入对准死区
                if abs(err_x) < DEADZONE_X:
                    aligned_count += 1
                    ep_chassis.drive_speed(0, 0, 0) # 暂时停止
                    
                    if aligned_count >= 10: # 持续10帧稳定则认为对准
                        print(f"[锁定] 目标 {cls_name} 已对准，开始最终冲刺...")
                        is_centering_mode = False
                        
                        # 1. 根据物体类型调整机械臂高度
                        target_arm_y = 150 if cls_name in TALL_GROUP else 70
                        ep_arm.moveto(x=160, y=target_arm_y).wait_for_completed()
                        
                        # 2. 获取最新TOF距离并执行直线冲刺
                        time.sleep(0.5)
                        dist = current_tof_dist_mm if (current_tof_dist_mm and current_tof_dist_mm > 0) else 300
                        # 转换为米，预留约 10mm 间距
                        move_dist = (dist + 10) / 1000.0
                        if 0 < move_dist < 0.8: # 安全距离限制
                            ep_chassis.move(x=move_dist, y=0, z=0, xy_speed=0.6).wait_for_completed()
                        
                        aligned_count = 0
                else:
                    # --- 执行旋转 PID ---
                    aligned_count = 0
                    # 计算旋转速度 (wz)
                    # 如果 err_x > 0 (目标在画面右侧)，机器人应顺时针转 (RoboMaster 中 wz 为负)
                    raw_out_z = pid_yaw.compute(err_x)
                    
                    # 限制旋转速度，防止摆动过猛 (建议范围 10-45 度/秒)
                    vz = max(-45, min(raw_out_z * -1, 45)) 
                    
                    # 仅控制旋转 (z)，前进(x)与平移(y)设为0
                    ep_chassis.drive_speed(x=0, y=0, z=vz)
            else:
                # 非对准模式或丢失目标时停止底盘
                ep_chassis.drive_speed(0, 0, 0)
                aligned_count = 0

            # 显示结果
            cv2.imshow("RoboMaster PID Rotation", img)
            
            key = cv2.waitKey(1)
            if key == ord('q'): 
                break
            elif key == ord('c'): 
                is_centering_mode = not is_centering_mode
                print(f">>> 对准模式: {'开启' if is_centering_mode else '关闭'}")

    except Exception as e:
        print(f"运行错误: {e}")
    finally:
        cam.stop()
        ep_robot.close()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
