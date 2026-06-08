import time
import cv2
import math
import numpy as np
from robomaster import robot
from ultralytics import YOLO

# ----------------- 核心视觉算法：计算瓶子倾斜角度 -----------------
def get_bottle_angle_and_draw(img, x1, y1, x2, y2):
    # (此函数与之前完全一致，计算 PCA 角度)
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
    # --- 新增：靶心偏移量 ---
    # 负数代表准星在画面偏上，底盘会提前停下，防止撞到瓶子
    # 正数代表准星在画面偏下，底盘会更靠近瓶子
    TARGET_OFFSET_Y = -30  # <--- ⚠️ 调试重点：如果还是撞，把这个数字调得更负（比如 -120）
    TARGET_OFFSET_X = 0    # 如果机械爪左右有偏差，可微调此项

    KP_XY = 0.003
    MAX_SPEED_XY = 0.25 
    MIN_SPEED_XY = 0.06  
    DEADZONE_XY = 30   

    KP_Z = 0.6           
    MAX_SPEED_Z = 25.0   
    MIN_SPEED_Z = 8.0    
    DEADZONE_Z = 10      
    # =================================================

    is_centering_mode = False
    # ⚠️ 新增：防抖与稳定确认变量
    aligned_frames_count = 0       # 连续对准的帧数计数器
    REQUIRED_ALIGNED_FRAMES = 1   # 需要连续多少帧都在死区内，才算真正停稳 (可调，通常 10-20)
    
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
            # 计算新的靶心坐标（加入了偏移量，使得目标点不再是绝对正中心）
            aim_x = width // 2 + TARGET_OFFSET_X
            aim_y = height // 2 + TARGET_OFFSET_Y
            
            # 画出真正的目标准星
            cv2.drawMarker(img, (aim_x, aim_y), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)

            #results = model(img, verbose=False)
            results = model(img, conf=0.15, iou=0.4, verbose=False)
            
            bottle_detected = False
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    if model.names[cls_id] == 'plastic-bottle':
                    #if model.names[cls_id] == 'spring':
                        bottle_detected = True
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        target_x = int((x1 + x2) / 2)
                        target_y = int((y1 + y2) / 2)
                        
                        # 画线连接当前瓶子中心和“偏移后的靶心”
                        cv2.line(img, (aim_x, aim_y), (target_x, target_y), (0, 255, 255), 1)
                        
                        err_angle = get_bottle_angle_and_draw(img, x1, y1, x2, y2)
                        break

            # ---------------- 底盘视觉伺服逻辑 (分步状态机 + 稳定确认) ----------------
            if is_centering_mode:
                if bottle_detected:
                    err_x = target_x - aim_x
                    err_y = target_y - aim_y

                    aligned_xy = abs(err_x) < DEADZONE_XY and abs(err_y) < DEADZONE_XY
                    aligned_z = abs(err_angle) < DEADZONE_Z

                    if aligned_xy and aligned_z:
                        # 1. 踩刹车
                        ep_chassis.drive_speed(x=0, y=0, z=0)
                        
                        # 2. 稳定计数器 +1
                        aligned_frames_count += 1
                        
                        cv2.putText(img, f"STABILIZING: {aligned_frames_count}/{REQUIRED_ALIGNED_FRAMES}", 
                                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

                        # 3. 如果连续多帧都稳定在死区内，彻底完成对准！
                        if aligned_frames_count >= REQUIRED_ALIGNED_FRAMES:
                            print("\n>>> 目标已锁定且停稳！自动关闭校准模式。")
                            cv2.putText(img, "LOCKED & READY!", (20, 80), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                            
                            is_centering_mode = False # 自动退出校准模式，防止再次乱动
                            aligned_frames_count = 0  # 计数器清零，为下一次做准备
                            
                            # 💡 你甚至可以在这里直接调用抓取动作：
                            # (可选) print("开始自动抓取...")
                            # (可选) 你的抓取代码...
                            
                    else:
                        # ⚠️ 只要有任意一帧偏离死区，计数器立刻清零，重新算起！
                        aligned_frames_count = 0
                        
                        vx, vy, vz = 0, 0, 0
                        
                        if not aligned_z:
                            cv2.putText(img, "STEP 1: ROTATING...", (20, 40), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                            vz = apply_speed_limits(err_angle * KP_Z, MIN_SPEED_Z, MAX_SPEED_Z)
                            vz = -vz 
                        else:
                            cv2.putText(img, "STEP 2: TRANSLATING...", (20, 40), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 100), 2)
                            vx = apply_speed_limits(-err_y * KP_XY, MIN_SPEED_XY, MAX_SPEED_XY)
                            vy = apply_speed_limits(err_x * KP_XY, MIN_SPEED_XY, MAX_SPEED_XY)

                        ep_chassis.drive_speed(x=vx, y=vy, z=vz)
                else:
                    ep_chassis.drive_speed(x=0, y=0, z=0)
                    aligned_frames_count = 0 # 丢失目标，计数器清零
                    cv2.putText(img, "TARGET LOST!", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                # 手动模式，确保底盘静止，计数器复位
                ep_chassis.drive_speed(x=0, y=0, z=0)
                aligned_frames_count = 0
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
                #ep_arm.moveto(x=160, y=100).wait_for_completed()
                #time.sleep(1)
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
