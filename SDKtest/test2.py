import time
import cv2
from robomaster import robot
from ultralytics import YOLO

def main():
    # 1. 加载模型
    model_path = './best.pt' 
    print(f"正在加载 YOLO 模型: {model_path} ...")
    model = YOLO(model_path)
    
    # 2. 实例化并连接机器人
    ep_robot = robot.Robot()
    print("正在通过 RNDIS 连接机器人...")
    ep_robot.initialize(conn_type="rndis")
    print("连接成功！")

    # 获取组件对象
    ep_arm = ep_robot.robotic_arm
    ep_gripper = ep_robot.gripper
    ep_camera = ep_robot.camera
    ep_chassis = ep_robot.chassis  # 新增底盘对象

    # 定义 PID 的比例系数 (Kp) 和速度限制，供后续调试
    # 数值越小底盘越平缓，数值越大反应越快但容易冲过头
    KP = 0.0015
    MAX_SPEED = 0.2  # 最大速度限制 (m/s)，非常保守的设定防止乱窜
    DEADZONE = 30    # 对准死区 (像素)，误差在这个范围内认为已经对准

    is_centering_mode = False # 自动校准模式开关

    try:
        print("移动至初始准备高位 (x=120, y=100)...")
        ep_arm.moveto(x=120, y=100).wait_for_completed()
        ep_gripper.open(power=50)
        time.sleep(1)

        print("正在开启视频流...")
        ep_camera.start_video_stream(display=False)
        print("视频流已启动。")
        print("====== 操作说明 ======")
        print("  [q] 退出程序")
        print("  [c] 开启/关闭 底盘自动对准模式 (Calibration)")
        print("  [g] 执行一次机械臂抓取测试")
        print("======================")

        while True:
            img = ep_camera.read_cv2_image(strategy="newest")
            if img is None:
                continue
            
            # 获取画面的宽、高以及中心点
            height, width, _ = img.shape
            frame_center_x = width // 2
            frame_center_y = height // 2
            
            # 在画面中心画一个蓝色的十字准星，代表我们要对准的目标点
            cv2.drawMarker(img, (frame_center_x, frame_center_y), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)

            results = model(img, verbose=False)
            
            target_bottle_x = None
            target_bottle_y = None
            bottle_detected = False

            # 解析检测结果
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]
                    
                    if cls_name == 'plastic-bottle':
                        bottle_detected = True
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(img, f'{cls_name} {conf:.2f}', (x1, y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        target_bottle_x = int((x1 + x2) / 2)
                        target_bottle_y = int((y1 + y2) / 2)
                        cv2.circle(img, (target_bottle_x, target_bottle_y), 5, (0, 0, 255), -1)
                        
                        # 画一条从瓶子中心到画面中心的连线，直观显示误差
                        cv2.line(img, (frame_center_x, frame_center_y), 
                                 (target_bottle_x, target_bottle_y), (0, 255, 255), 1)
                        break # 假设画面中只有一个目标，找到就跳出

            # ---------------- 底盘视觉伺服逻辑 ----------------
            if is_centering_mode:
                if bottle_detected:
                    # 计算误差 (Error = 目标位置 - 当前画面中心)
                    err_x = target_bottle_x - frame_center_x
                    err_y = target_bottle_y - frame_center_y

                    # 判断是否已经进入对准死区
                    if abs(err_x) < DEADZONE and abs(err_y) < DEADZONE:
                        ep_chassis.drive_speed(x=0, y=0, z=0)
                        cv2.putText(img, "STATUS: ALIGNED!", (20, 50), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                    else:
                        cv2.putText(img, "STATUS: CENTERING...", (20, 50), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)
                        
                        # 速度映射：
                        # 如果瓶子在画面上方 (err_y < 0)，需要底盘向前走，所以 X 轴速度为正： vx = -err_y * KP
                        # 如果瓶子在画面右侧 (err_x > 0)，需要底盘向右走，所以 Y 轴速度为正： vy = err_x * KP
                        # ⚠️ 注意：如果测试时发现方向反了，直接在这里加个负号即可
                        vx = -err_y * KP 
                        vy = err_x * KP  

                        # 限制最大速度，防止暴冲
                        vx = max(-MAX_SPEED, min(MAX_SPEED, vx))
                        vy = max(-MAX_SPEED, min(MAX_SPEED, vy))

                        # 发送底盘运动控制指令
                        ep_chassis.drive_speed(x=vx, y=vy, z=0)
                else:
                    # 开启了校准模式但没看到瓶子，紧急刹车
                    ep_chassis.drive_speed(x=0, y=0, z=0)
                    cv2.putText(img, "STATUS: LOST TARGET - STOPPED", (20, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            else:
                # 没开启校准模式，确保底盘静止
                ep_chassis.drive_speed(x=0, y=0, z=0)
                cv2.putText(img, "STATUS: MANUAL MODE", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            # ------------------------------------------------

            cv2.imshow("Bottle Detection & Tracking", img)

            # 键盘监听
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("收到退出指令...")
                break
            elif key == ord('c'):
                is_centering_mode = not is_centering_mode
                state = "开启" if is_centering_mode else "关闭"
                print(f">>> 底盘自动校准模式已 {state}")
            elif key == ord('g'):
                # 抓取测试前强制停止底盘
                ep_chassis.drive_speed(x=0, y=0, z=0)
                is_centering_mode = False
                
                print("\n>>> 开始执行夹取测试流程...")
                ep_arm.moveto(x=160, y=-50).wait_for_completed()
                time.sleep(1)
                ep_gripper.close(power=50)
                time.sleep(2)
                ep_arm.moveto(x=120, y=100).wait_for_completed()
                time.sleep(1)
                ep_gripper.open(power=50)
                time.sleep(2)
                print(">>> 夹取测试结束。\n")

    except Exception as e:
        print(f"运行过程中发生错误: {e}")

    finally:
        print("清理资源并断开连接...")
        ep_chassis.drive_speed(x=0, y=0, z=0) # 退出前务必刹车
        ep_camera.stop_video_stream()
        cv2.destroyAllWindows()
        ep_gripper.unsub_status() 
        ep_robot.close()
        print("测试完成！")

if __name__ == '__main__':
    main()
