import cv2
import time
import threading
from ultralytics import YOLO

class FastCameraStream:
    """
    多线程摄像头加速类：强制读取 MJPG 压缩流，并只保留最新帧以杜绝延迟
    """
    def __init__(self, src=0, width=1280, height=720, fps=30):
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        
        # 强制指定 MJPG 压缩格式与高帧率 (解决底层硬件卡顿的核心)
       
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        
        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头，请确认设备节点 /dev/video0 是否正确挂载")
            
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        
        # 启动后台读帧线程
        self.thread = threading.Thread(target=self._update, args=())
        self.thread.daemon = True
        self.thread.start()

    def _update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.cap.release()


def main():
    # =================================================================
    # 1. 加载您的专属 YOLO 模型
    # =================================================================
    print("[INFO] 正在加载 YOLO 模型 best.pt，请稍候 (首次加载可能会进行 TensorRT/引擎优化)...")
    model = YOLO("best.pt")
    
    # =================================================================
    # 2. 启动极速多线程摄像头总线
    # =================================================================
    print("[INFO] 正在启动外接摄像头 (/dev/video0，MJPG @ 720P)...")
    cam = FastCameraStream(src=0, width=1280, height=720, fps=30)
    
    # 预热摄像头，等待几帧数据稳定
    time.sleep(1.0)
    
    prev_time = time.time()
    print("[INFO] 流水线已就绪，按 'q' 键退出预览。")

    try:
        while True:
            # 获取最新的一帧画面
            frame = cam.read()
            if frame is None:
                continue
            
            # =================================================================
            # 3. 执行 AI 推理
            # verbose=False 用于禁止在终端疯狂打印单帧检测文本，保持终端清爽
            # conf=0.5 表示只绘制置信度大于 50% 的目标，您可以根据实际效果微调
            # =================================================================
            results = model(frame, verbose=False, conf=0.5)
            
            # 直接使用 YOLO 自带的高效绘图函数，一键画好所有的检测框、标签和颜色
            annotated_frame = results[0].plot()
            
            # =================================================================
            # 4. 计算并显示真实的流水线 FPS
            # =================================================================
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time
            
            # 在画面左上角绘制 FPS
            cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            
            # 实时显示画面
            cv2.imshow("YOLOv8 Bottle Detection Test", annotated_frame)
            
            # 监听键盘事件，按 'q' 键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        # 优雅释放所有资源
        print("[INFO] 正在关闭总线并释放硬件资源...")
        cam.stop()
        cv2.destroyAllWindows()
        print("[INFO] 程序已退出。")

if __name__ == "__main__":
    main()
