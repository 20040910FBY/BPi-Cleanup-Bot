#!/usr/bin/env python3
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class USBCameraNode(Node):
    def __init__(self):
        super().__init__('usb_cam_node')
        # 声明发布者，发布到 /external_cam/image 话题
        self.publisher_ = self.create_publisher(Image, '/external_cam/image', 10)
        self.bridge = CvBridge()
        
        # 打开 USB 摄像头 (根据系统挂载情况调整设备号，通常为 /dev/video0 或 /dev/video2)
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        
        if not self.cap.isOpened():
            self.get_logger().error("无法打开 USB 摄像头！请检查设备端口。")
            return
            
        # 设置定时器，以 30Hz 频率捕获和发布图像
        self.timer = self.create_timer(1.0 / 30.0, self.timer_callback)
        self.get_logger().info("外接 USB 摄像头节点已就绪，正在持续推流...")

    def timer_callback(self):
        ret, frame = self.cap.read()
        if ret:
            # 将 BGR 图像转换为 ROS 标准 Image 消息
            frame = cv2.resize(frame,(640,360))
            msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "external_camera_link"
            self.publisher_.publish(msg)
        else:
            self.get_logger().warn("读取摄像头帧失败。")

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = USBCameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
