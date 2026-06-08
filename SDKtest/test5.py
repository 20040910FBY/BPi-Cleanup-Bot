import time
import cv2
import math
import numpy as np
from robomaster import robot
from ultralytics import YOLO

# ----------------- 核心视觉算法：计算瓶子倾斜角度 -----------------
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
    if angle < 0: angle += 180
        
    err_angle = 90 - angle 
    print("err_angle:",err_angle)
    return err_angle

def apply_speed_limits(val, min_val, max_val):
    if val == 0: return 0
    if abs(val) < min_val: return min_val if val > 0 else -min_val
    if abs(val) > max_val: return max_val if val > 0 else -max_val
    return val

def main():
    model_path = './best.pt' 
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

    # ================= 运动控制参数 =================
    TARGET_OFFSET_Y = -20  
    TARGET_OFFSET_X = 0    

    KP_XY = 0.002
    MAX_SPEED_XY = 0.1 
    # ⚠️ 降低最小速度：从 0.06 降到 0.03，减少撞击感和震荡
    MIN_SPEED_XY = 0.03  
    DEADZONE_XY = 15   

    KP_Z = 0.6
               
    MAX_SPEED_Z = 25.0   
    # ⚠️ 降低最小旋转速度：从 8.0 降到 4.0
    MIN_SPEED_Z = 4.0    
    DEADZONE_Z = 5      
    # =================================================

    is_centering_mode = False
    aligned_frames_count = 0       
    REQUIRED_ALIGNED_FRAMES = 3   
    
    # ⚠️ 新增：目标平滑滤波变量 (EMA 滤波器)
    smooth_tx = None
    smooth_ty = None
    smooth_angle = None
    # 平滑系数 (0~1)：越小越平滑但有延迟感，越大响应越快但越抖。0.3-0.5 是视觉伺服的最佳甜点区
    ALPHA = 0.25  

    try:
        ep_arm.moveto(x=160, y=100).wait_for_completed()
        ep_gripper.open(power=50)
        time.sleep(1)

        print("正在开启视频流...")
        ep_camera.start_video_stream(display=False)

        while True:
            img = ep_camera.read_cv2_image(strategy="newest")
            if img is None: continue
            
            height, width, _ = img.shape
            aim_x = width // 2 + TARGET_OFFSET_X
            aim_y = height // 2 + TARGET_OFFSET_Y
            cv2.drawMarker(img, (aim_x, aim_y), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)

            results = model(img, verbose=False)
            
            bottle_detected = False
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    if model.names[cls_id] == 'asamu':
                        bottle_detected = True
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        raw_target_x = int((x1 + x2) / 2)
                        raw_target_y = int((y1 + y2) / 2)
                        raw_err_angle = get_bottle_angle_and_draw(img, x1, y1, x2, y2)
                        
                        # ---------------- 1. 修复角度跳变与平滑 ----------------
                        # ⚠️ 应用 EMA 平滑滤波前，必须做最短路径对齐，消除 180 度周期跳变
                        if smooth_tx is None:
                            smooth_tx = raw_target_x
                            smooth_ty = raw_target_y
                            smooth_angle = raw_err_angle
                        else:
                            smooth_tx = ALPHA * raw_target_x + (1 - ALPHA) * smooth_tx
                            smooth_ty = ALPHA * raw_target_y + (1 - ALPHA) * smooth_ty
                            
                            # 计算当前角度与历史平滑角度的最短偏差 (解决 89° 与 -89° 实际只差 2° 的问题)
                            angle_diff = (raw_err_angle - smooth_angle + 90) % 180 - 90
                            smooth_angle += ALPHA * angle_diff

                        # 画一条线连接平滑后的目标点和靶心
                        cv2.circle(img, (int(smooth_tx), int(smooth_ty)), 6, (0, 255, 255), -1)
                        cv2.line(img, (aim_x, aim_y), (int(smooth_tx), int(smooth_ty)), (0, 255, 255), 1)
                        break

            # ---------------- 2. 底盘全向协同视觉伺服逻辑 ----------------
            if is_centering_mode:
                if bottle_detected:
                    err_x = smooth_tx - aim_x
                    err_y = smooth_ty - aim_y
                    err_angle_use = smooth_angle

                    aligned_xy = abs(err_x) < DEADZONE_XY and abs(err_y) < DEADZONE_XY
                    aligned_z = abs(err_angle_use) < DEADZONE_Z

                    if aligned_xy and aligned_z:
                        ep_chassis.drive_speed(x=0, y=0, z=0)
                        aligned_frames_count += 1
                        cv2.putText(img, f"STABILIZING: {aligned_frames_count}/{REQUIRED_ALIGNED_FRAMES}", 
                                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

                        if aligned_frames_count >= REQUIRED_ALIGNED_FRAMES:
                            print("\n>>> 目标已锁定且停稳！自动关闭校准模式。")
                            cv2.putText(img, "LOCKED & READY!", (20, 80), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                            is_centering_mode = False 
                            aligned_frames_count = 0  
                    else:
                        aligned_frames_count = 0
                        
                        # ⚠️ 取消 STEP 1 和 STEP 2 的强行互斥，改为全向协同控制 (公转对准)
                        cv2.putText(img, f"ALIGNING... E_Ang:{err_angle_use:.1f}", (20, 40), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                        
                        # 1. 旋转控制：修正角度
                        vz = 0
                        if not aligned_z:
                            vz = apply_speed_limits(err_angle_use * KP_Z, MIN_SPEED_Z, MAX_SPEED_Z)
                            vz = -vz  # 根据你的底盘转向习惯保持不变
                            
                        # 2. 平移控制：实时纠正旋转带来的视野偏移，始终将目标锁在画面中心
                        # 引入动态抑制：如果角度偏差极大，优先保证画面不丢，适当降低平移激进程度
                        speed_attenuation = 1.0 if abs(err_angle_use) < 30 else 0.7
                        
                        vx = apply_speed_limits(-err_y * KP_XY * speed_attenuation, MIN_SPEED_XY, MAX_SPEED_XY)
                        vy = apply_speed_limits(err_x * KP_XY * speed_attenuation, MIN_SPEED_XY, MAX_SPEED_XY)

                        # 输出协同指令：边侧移边旋转，实现完美画弧线绕桩公转
                        ep_chassis.drive_speed(x=vx, y=vy, z=vz)
                else:
                    ep_chassis.drive_speed(x=0, y=0, z=0)
                    aligned_frames_count = 0 
                    smooth_tx, smooth_ty, smooth_angle = None, None, None
                    cv2.putText(img, "TARGET LOST!", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                ep_chassis.drive_speed(x=0, y=0, z=0)
                aligned_frames_count = 0
                smooth_tx, smooth_ty, smooth_angle = None, None, None
                cv2.putText(img, "MANUAL MODE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow("Bottle Detection & Tracking", img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('c'):
                is_centering_mode = not is_centering_mode
                print(f">>> 自动校准 {'开启' if is_centering_mode else '关闭'}")
            elif key == ord('g'):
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

if __name__ == '__main__':
    main()
