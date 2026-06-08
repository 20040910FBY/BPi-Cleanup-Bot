import time
from robomaster import robot

def main():
    # 实例化机器人对象
    ep_robot = robot.Robot()
    
    # 使用 RNDIS 模式连接（通过 USB 线连接电脑与机器人）
    print("正在通过 RNDIS 连接机器人...")
    ep_robot.initialize(conn_type="rndis")
    print("连接成功！")

    # 获取机械臂和机械爪对象
    ep_arm = ep_robot.robotic_arm
    ep_gripper = ep_robot.gripper

    print("开始执行夹取测试流程...")

    try:
        # 1. 完全张开机械爪
        # power: 机械爪开合力度 (1-100)
        print("1. 张开机械爪")
        ep_gripper.open(power=50)
        time.sleep(2)

        # 2. 机械臂移动到初始高位 (准备姿态)
        # x: 机械臂末端在水平方向的坐标 (mm)
        # y: 机械臂末端在垂直方向的坐标 (mm)
        print("2. 移动至初始准备高位")
        ep_arm.moveto(x=120, y=100).wait_for_completed()
        time.sleep(1)

        # 3. 机械臂下降，模拟靠近倒下的瓶子
        # ⚠️ 注意：这里的 y 坐标可能为负数，具体取决于你希望下降的深度。
        # 测试时请将手放在急停开关或电源附近，防止撞击桌面！
        print("3. 机械臂下降")
        ep_arm.moveto(x=160, y=-50).wait_for_completed()
        time.sleep(1)

        # 4. 闭合机械爪，模拟抓取瓶子
        print("4. 闭合机械爪 (抓取)")
        ep_gripper.close(power=50)
        time.sleep(2)

        # 5. 抬起机械臂，模拟提起瓶子
        print("5. 抬起机械臂")
        ep_arm.moveto(x=120, y=100).wait_for_completed()
        time.sleep(1)

        # 6. 张开机械爪，模拟放置瓶子
        print("6. 释放机械爪")
        ep_gripper.open(power=50)
        time.sleep(2)

    except Exception as e:
        print(f"运行过程中发生错误: {e}")

    finally:
        # 7. 流程结束，机械臂居中复位并断开连接
        print("7. 机械臂复位并断开连接")
        #ep_arm.recenter().wait_for_completed()
        ep_gripper.unsub_status() # 取消订阅状态(可选)
        ep_robot.close()
        print("测试完成！")

if __name__ == '__main__':
    main()
