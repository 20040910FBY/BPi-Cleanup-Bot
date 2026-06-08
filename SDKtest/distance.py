import time
from robomaster import robot

# 全局变量：存储最新的 TOF 红外测距数据
current_distance_mm = None
current_reliability = None

def tof_distance_callback(distance_data):
    """
    红外模块高频回调函数 (50Hz)
    数据结构: [距离(mm), 可信度(0-255), 保留位, 保留位]
    """
    global current_distance_mm, current_reliability
    if len(distance_data) >= 2:
        current_distance_mm = distance_data[0]
        current_reliability = distance_data[1]

def main():
    # 1. 初始化 RoboMaster EP 机器人
    ep_robot = robot.Robot()
    
    print("[INFO] 正在通过 RNDIS (USB直连) 连接机器人...")
    # ⚠️ 核心修改：将连接方式从 "ap" 改为 "rndis"
    ep_robot.initialize(conn_type="rndis")
    print("[INFO] RNDIS 连接成功！极低延迟通道已建立。")
    
    # 2. 获取传感器对象并订阅红外数据
    ep_sensor = ep_robot.sensor
    print("[INFO] 正在开启红外测距仪 (订阅频率: 50Hz)...")
    ep_sensor.sub_distance(freq=50, callback=tof_distance_callback)
    
    time.sleep(0.5)  # 等待传感器数据流稳定
    
    print("\n" + "="*60)
    print("         红外测距仪 (TOF) RNDIS 极速响应测试         ")
    print("  请将目标饮料瓶放置在红外传感器前方，前后拉动观察   ")
    print("  按 Ctrl + C 随时退出程序                           ")
    print("="*60 + "\n")
    
    try:
        while True:
            if current_distance_mm is not None:
                # 换算为米
                distance_m = current_distance_mm * 0.001
                
                # 评估红外反射信号质量
                # 曲面瓶身极易导致信号散射，可信度过低时数据可能会失真
                if current_reliability > 100:
                    sig_status = "信号极佳"
                elif current_reliability > 40:
                    sig_status = "信号可用"
                else:
                    sig_status = "无有效反射/超出量程"
                
                # 格式化输出实时测距信息
                print(f"目标距离: {distance_m:.3f} 米 ({current_distance_mm:4d} mm) | "
                      f"信号强度: {current_reliability:3d}/255 [{sig_status}]")
            else:
                print("等待红外测距仪回传首帧数据...")
                
            # 降低终端打印刷屏率，后台 50Hz 回调不受影响
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\n[INFO] 接收到中断指令，准备停止测试...")
    except Exception as e:
        print(f"\n[ERROR] 发生未知错误: {e}")
    finally:
        # 3. 安全释放硬件资源
        try:
            print("[INFO] 正在取消红外数据订阅...")
            ep_sensor.unsub_distance()
        except:
            pass
        print("[INFO] 正在断开 RNDIS 连接...")
        ep_robot.close()
        print("[INFO] 硬件资源已释放，程序退出。")

if __name__ == '__main__':
    main()
