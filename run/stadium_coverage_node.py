#!/usr/bin/env python3
import math
import yaml
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from nav2_msgs.action import NavigateToPose
import fields2cover as f2c


class StadiumCoverageCoordinator(Node):
    def __init__(self):
        super().__init__('stadium_coverage_node')
        
        # 1. 动作客户端与可视化发布器
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.path_pub = self.create_publisher(Path, 'coverage_preview_path', 10)
        
        self.waypoints = []
        self.current_wp_idx = 0
        self.goal_handle = None
        self.mission_started = False
        
        self.get_logger().info("--- 体育场全覆盖大脑部署就绪 ---")
        self.generate_and_preview_path()
        
        # 2. 异步检查 Nav2 服务器状态
        self.get_logger().info("正在建立与 Nav2 底盘引擎的通信...")
        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().warn("⚠️ 尚未检测到 Nav2 导航栈！进入纯预览模式。可在 RViz2 中查看轨迹。")
        else:
            self.get_logger().info("✅ 通信握手成功！请在 RViz2 中确认绿色轨迹路线是否规整。")
            self.get_logger().info("👉 确认无误后，请在终端输入大写字母 'G' 并回车正式发车：")
            self.timer = self.create_timer(1.0, self.wait_for_user_confirmation)

    def wait_for_user_confirmation(self):
        """控制台交互：确认轨迹无误后再启动底盘"""
        if self.mission_started:
            return
            
        import select, sys
        i, _, _ = select.select([sys.stdin], [], [], 0.1)
        if i:
            user_input = sys.stdin.readline().strip()
            if user_input.upper() == 'G':
                self.mission_started = True
                self.timer.cancel()
                self.get_logger().info("🚀 收到启动指令！底盘物理越权开启，开始追踪覆盖航点...")
                self.send_next_goal()

    def get_clean_cell_from_map(self, yaml_path, pgm_path):
        """内嵌的极简地图解析器：直接提取完美黑白地图的坐标，无需任何额外滤波处理"""
        # 1. 读取坐标系参数
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
            res = config.get('resolution', 0.05)
            origin = config.get('origin', [0.0, 0.0, 0.0])

        # 2. 读取处理好的精修地图
        img = cv2.imread(pgm_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"无法读取地图文件: {pgm_path}")
        h, _ = img.shape
        _, binary = cv2.threshold(img, 250, 255, cv2.THRESH_BINARY)
        
        # 3. 提取轮廓
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        max_idx = np.argmax([cv2.contourArea(c) for c in contours])
        cell = f2c.Cell()

        def add_ring(contour, is_outer):
            # 抽稀顶点
            epsilon = (0.02 if is_outer else 0.005) * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) < 3: return
            
            # 像素转世界坐标
            pts = []
            for pt in approx:
                px, py = pt[0][0], pt[0][1]
                pts.append((origin[0] + (px * res), origin[1] + ((h - py) * res)))
                
            # 拓扑安全校验：外环必须逆时针，内孔必须顺时针
            area = sum(pts[i][0]*pts[(i+1)%len(pts)][1] - pts[(i+1)%len(pts)][0]*pts[i][1] for i in range(len(pts)))
            if (area > 0) != is_outer:
                pts.reverse()
                
            ring = f2c.LinearRing()
            for wx, wy in pts: ring.addPoint(wx, wy)
            ring.addPoint(pts[0][0], pts[0][1])
            cell.addRing(ring)

        # 注入最外层边界
        add_ring(contours[max_idx], True)
        # 注入内部障碍物孔洞
        for i, c in enumerate(contours):
            if i != max_idx and hierarchy[0][i][3] == max_idx and cv2.contourArea(c) > 20:
                add_ring(c, False)
                
        return cell

    def generate_and_preview_path(self):
        """解析地图、解算运筹曲线并实时投射至 RViz2"""
        robot = f2c.Robot()
        robot.robot_width = 0.40
        robot.op_width = 0.35
        # 因为抛弃了曲线连接，这里的值已不再重要，但必须保留参数
        robot.min_radius = 0.01 
        robot.max_vel = 0.2

        self.get_logger().info("🔍 提取地图几何边界与孤岛矩阵...")
        try:
            # 💡 直接调用我们内嵌的解析器，读取你精修过的图
            cell = self.get_clean_cell_from_map(yaml_path='my_map_scn.yaml', pgm_path='my_map_fixed3.pgm')
        except Exception as e:
            self.get_logger().error(f"地图解析异常，请检查轮廓闭合度: {e}")
            return

        # --- 1. 解算往返直线（Swaths） ---
        sg = f2c.SG_BruteForce()
        try:
            # 自动计算最优角度（顺着最长墙壁走）
            obj_func = f2c.OBJ_SwathLength() 
            opt_angle = sg.computeBestAngle(obj_func, robot.op_width, cell)
        except:
            opt_angle = 0.0

        swaths = sg.generateSwaths(opt_angle, robot.op_width, cell)
        sorted_swaths = f2c.RP_Boustrophedon().genSortedSwaths(swaths)
        
        # --- 2. 直接提取纯直线的端点（已彻底抛弃拖拉机曲线） ---
        self.waypoints.clear()
        rviz_path = Path()
        rviz_path.header.frame_id = 'map'
        rviz_path.header.stamp = self.get_clock().now().to_msg()
        
        # 遍历生成的平行线段
        for i in range(sorted_swaths.size()):
            swath = sorted_swaths.at(i)
            line = swath.getPath()
            
            # 获取当前线段的起点和终点
            p_start = line.startPoint()
            p_end = line.endPoint()
            
            # 计算这条直线的朝向角度
            yaw = math.atan2(p_end.getY() - p_start.getY(), p_end.getX() - p_start.getX())
            qz = math.sin(yaw / 2.0)
            qw = math.cos(yaw / 2.0)
            
            # 构建起点 Pose
            pose_start = PoseStamped()
            pose_start.header = rviz_path.header
            pose_start.pose.position.x = float(p_start.getX())
            pose_start.pose.position.y = float(p_start.getY())
            pose_start.pose.orientation.z = qz
            pose_start.pose.orientation.w = qw
            
            # 构建终点 Pose
            pose_end = PoseStamped()
            pose_end.header = rviz_path.header
            pose_end.pose.position.x = float(p_end.getX())
            pose_end.pose.position.y = float(p_end.getY())
            pose_end.pose.orientation.z = qz
            pose_end.pose.orientation.w = qw
            
            # 将起点和终点依次加入目标点列表
            self.waypoints.append(pose_start)
            self.waypoints.append(pose_end)
            
            # 添加到 RViz 预览轨迹中
            rviz_path.poses.append(pose_start)
            rviz_path.poses.append(pose_end)
            
        self.path_pub.publish(rviz_path)
        self.path_pub_timer = self.create_timer(2.0, lambda: self.path_pub.publish(rviz_path))
        
        self.get_logger().info(f"🎯 提取完毕，剥离转弯弧线！共生成 {len(self.waypoints)} 个直线端点。")

    def send_next_goal(self):
        if self.current_wp_idx >= len(self.waypoints):
            self.get_logger().info("🏆 全图覆盖任务彻底结束。")
            return
            
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = self.waypoints[self.current_wp_idx]
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        
        x = goal_msg.pose.pose.position.x
        y = goal_msg.pose.pose.position.y
        self.get_logger().info(f"前往航点 [{self.current_wp_idx+1}/{len(self.waypoints)}]: X={x:.2f}, Y={y:.2f}")
        
        send_goal_future = self.nav_client.send_goal_async(goal_msg)
        send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        self.goal_handle = future.result()
        if not self.goal_handle.accepted:
            self.get_logger().warn("目标被拒，底盘平滑越过至下一航点...")
            self.current_wp_idx += 1
            self.send_next_goal()
            return
        
        self.goal_handle.get_result_async().add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        self.current_wp_idx += 1
        self.send_next_goal()


def main(args=None):
    rclpy.init(args=args)
    node = StadiumCoverageCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("捕获到终止指令，正在安全断开底层连接...")
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
