import time
import cv2
from robomaster import robot
from ultralytics import YOLO

def main():
    # 1. 加载你训练好的 YOLO11 模型
    # 请替换为你实际的模型文件路径，例如 'runs/detect/train/weights/best.pt'
    model_path = './best.pt' 
    print(f"正在加载 YOLO 模型: {model_path} ...")
    model = YOLO(model_path)
    
    # 实例化机器人对象
    ep_robot = robot.Robot()
    
    # 使用 RNDIS 模式连接
    print("正在通过 RNDIS 连接机器人...")
    ep_robot.initialize(conn_type="rndis")
    #ep_robot.initialize(conn_type="ap")
    print("连接成功！")

    # 获取组件对象
    ep_arm = ep_robot.robotic_arm
    ep_gripper = ep_robot.gripper
    ep_camera = ep_robot.camera

    try:
        # 首先移动到你设定的初始高位，作为观察和准备姿态
        print("移动至初始准备高位 (x=120, y=100)...")
        ep_arm.moveto(x=120, y=100).wait_for_completed()
        time.sleep(1)
        
        # 确保机械爪初始处于张开状态
        ep_gripper.open(power=50)
        time.sleep(1)
        # 开启视频流
        print("正在开启视频流...")
        ep_camera.start_video_stream(display=False)
        
        print("视频流已启动。")
        print("操作说明：")
        print("  -> 在弹出的画面窗口中按 'q' 键退出程序")
        print("  -> 在弹出的画面窗口中按 'g' 键执行一次抓取动作测试")

        while True:
            # 读取最新的一帧图像
            img = ep_camera.read_cv2_image(strategy="newest")
            if img is None:
                continue

            # 使用 YOLO 进行推理
            # verbose=False 避免控制台打印过多信息影响查看
            results = model(img, verbose=False)
            
            # 遍历检测结果并绘制边界框
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    # 获取类别 ID 和名称
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]
                    
                    # 筛选你的目标标签 'plastic-bottle'
                    if cls_name == 'plastic-bottle':
                        # 获取坐标和置信度
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        
                        # 在图像上画框和标签
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(img, f'{cls_name} {conf:.2f}', (x1, y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        # 计算瓶子中心点（为后续底盘/机械臂对准做准备）
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        cv2.circle(img, (center_x, center_y), 5, (0, 0, 255), -1)

            # 显示实时画面
            cv2.imshow("Bottle Detection View", img)

            # 监听键盘输入
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("收到退出指令，结束识别循环...")
                break
                
            elif key == ord('g'):
                print("\n>>> 开始执行夹取测试流程...")
                # 3. 机械臂下降
                print("3. 机械臂下降")
                ep_arm.moveto(x=160, y=-50).wait_for_completed()
                time.sleep(1)

                # 4. 闭合机械爪
                print("4. 闭合机械爪 (抓取)")
                ep_gripper.close(power=50)
                time.sleep(2)

                # 5. 抬起机械臂
                print("5. 抬起机械臂")
                ep_arm.moveto(x=120, y=100).wait_for_completed()
                time.sleep(1)

                # 6. 张开机械爪
                print("6. 释放机械爪")
                ep_gripper.open(power=50)
                time.sleep(2)
                print(">>> 夹取测试结束，继续观察画面。\n")

    except Exception as e:
        print(f"运行过程中发生错误: {e}")

    finally:
        # 流程结束，清理资源
        print("清理资源并断开连接...")
        ep_camera.stop_video_stream()
        cv2.destroyAllWindows()
        ep_gripper.unsub_status() 
        ep_robot.close()
        # 严格遵守：永远不调用 recenter
        print("测试完成！")

if __name__ == '__main__':
    main()
