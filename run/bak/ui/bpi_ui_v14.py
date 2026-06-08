#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BPi - BottlePick AI UI

V14 修复：
1) 继承 V11：基础系统阶段不显示旧 /plan 或历史覆盖路径；
2) 继续保留 V12 的 initialpose JSON 生成修复；
3) 修复标定后 UI 闪退：后台 ros2 topic pub / service 线程不再直接操作 QTextEdit，而是通过 Qt signal 回到主线程写日志；
4) 地图拖拽标定时先绘制箭头，再可靠发布 /initialpose；
5) Nav2 启动后自动多次激活 /map_server 和 /amcl，标定前也会先确保 AMCL active。

功能：
- 分步/一键启动 Robomaster、雷达、外置相机、Nav2、RViz、BottlePick 主程序
- 显示 /map、coverage_preview_path、/plan、AMCL 位姿与实际轨迹
- 在 UI 中完成 2D Pose Estimate，并发布 /initialpose
- 显示内置/外置摄像头图像
- 向 integrated_coverage_bottle_node_v36.py 发送 G 开始任务

运行前：
    sudo apt install python3-pyqt5
    source /opt/ros/<distro>/setup.bash
    source ~/你的工作空间/install/setup.bash
    python3 bpi_ui_v14.py
"""

import os
import sys
import time
import math
import json
import signal
import subprocess
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from PyQt5.QtCore import Qt, QThread, QObject, pyqtSignal, pyqtSlot, QTimer, QPointF, QRectF
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QBrush, QPolygonF, QTextCursor, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QGridLayout, QSplitter, QTextEdit, QLineEdit, QPlainTextEdit,
    QGroupBox, QFormLayout, QScrollArea, QMessageBox, QTabWidget, QCheckBox, QFileDialog, QSizePolicy
)

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image, Range
    from nav_msgs.msg import OccupancyGrid, Path as RosPath
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from cv_bridge import CvBridge
except Exception as e:
    rclpy = None
    ROS_IMPORT_ERROR = e
else:
    ROS_IMPORT_ERROR = None

DEFAULT_WORKDIR = os.environ.get("BPI_WORKDIR", os.path.dirname(os.path.abspath(__file__)))

DEFAULT_COMMANDS = {
    "chassis": "ros2 launch robomaster_ros main.launch model:=ep conn_type:=rndis tof_0:=true tof.enabled:=true",
    "lidar": "ros2 launch ydlidar_ros2_driver x3_ydlidar_launch.py",
    "external_camera": "python3 -u usb_cam_node.py",
    "nav2": "ros2 launch nav2_bringup bringup_launch.py use_sim_time:=False map:=/home/jetson/Desktop/stadium_coverage_node/my_map.yaml params_file:=/home/jetson/my_nav2_params.yaml use_composition:=False autostart:=True",
    "rviz": "ros2 run rviz2 rviz2 -d $(ros2 pkg prefix nav2_bringup)/share/nav2_bringup/rviz/nav2_default_view.rviz",
    "bottlepick": (
        "python3 integrated_coverage_bottle_node_v36.py --ros-args "
        "-p dropoff_x:=-6.4 -p dropoff_y:=1.15 -p dropoff_yaw:=3.1416 "
        "-p can_dropoff_x:=-6.4 -p can_dropoff_y:=3.5 -p can_dropoff_yaw:=3.1416 "
        "-p grab_required_aligned_frames:=1 -p coverage_grid_axis:=col "
        "-p coverage_op_width:=0.25 -p coverage_endpoint_trim_m:=0.20 "
        "-p coverage_cell_erosion_m:=0.30 -p coverage_swath_min_clearance_m:=0.30 "
        "-p coverage_grid_min_segment_m:=0.50 -p coverage_inner_obstacle_keepout_m:=0.55 "
        "-p coverage_near_obstacle_min_clearance_m:=0.60 "
        "-p show_debug_image:=False"
    ),
}


# 启动前清理旧进程使用的匹配规则。
# 注意：这些规则只在用户点击启动按钮时执行，用于清掉上一次闪退残留的节点。
STALE_PROCESS_PATTERNS = {
    "chassis": [
        "ros2 launch robomaster_ros main.launch",
        "robomaster_ros",
        "robomaster_node",
    ],
    "lidar": [
        "ros2 launch ydlidar_ros2_driver x3_ydlidar_launch.py",
        "x3_ydlidar_launch.py",
        "ydlidar_ros2_driver",
        "ydlidar_driver",
    ],
    "external_camera": [
        "usb_cam_node.py",
    ],
    "nav2": [
        "ros2 launch nav2_bringup bringup_launch.py",
        "nav2_bringup",
        "controller_server",
        "planner_server",
        "bt_navigator",
        "behavior_server",
        "recoveries_server",
        "waypoint_follower",
        "map_server",
        "amcl",
        "lifecycle_manager_navigation",
    ],
    "rviz": [
        "rviz2",
    ],
    # V10：这里不要再使用过宽的 integrated_coverage_bottle_node 匹配，
    # 否则在某些 shell/调试环境下可能误匹配到当前 UI 启动链路，导致点击启动 BPi 时 UI 被误杀。
    # 只清理明确的 V36 主程序残留。
    "bottlepick": [
        "integrated_coverage_bottle_node_v36.py",
    ],
}


def _current_process_protected_pids() -> set:
    """返回当前 UI 进程及其父进程链，清理旧进程时绝对不能杀这些 PID。"""
    protected = {os.getpid()}
    pid = os.getpid()
    for _ in range(16):
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="ignore") as f:
                stat = f.read().split()
            ppid = int(stat[3])
        except Exception:
            break
        if ppid <= 1 or ppid in protected:
            break
        protected.add(ppid)
        pid = ppid
    return protected


def _find_pids_by_patterns(patterns: List[str]) -> Dict[int, str]:
    """按命令行关键字查找残留进程。跳过当前 BPi UI 进程、父进程链和 pgrep 自身。"""
    protected_pids = _current_process_protected_pids()
    current_pid = os.getpid()
    result: Dict[int, str] = {}
    for pat in patterns:
        pat = (pat or "").strip()
        if not pat:
            continue
        try:
            completed = subprocess.run(
                ["pgrep", "-af", pat],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.0,
            )
        except Exception:
            continue
        for line in completed.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if not parts:
                continue
            try:
                pid = int(parts[0])
            except Exception:
                continue
            cmdline = parts[1] if len(parts) > 1 else ""
            # V10：绝对跳过当前 UI 进程和父进程链，避免清理逻辑误杀自己。
            if pid == current_pid or pid in protected_pids:
                continue
            if "pgrep -af" in cmdline:
                continue
            if "bpi_ui_" in cmdline or "bpi_ui.py" in cmdline:
                continue
            if "python3 bpi_ui" in cmdline or "python bpi_ui" in cmdline:
                continue
            result[pid] = cmdline
    return result


def cleanup_stale_processes(patterns: List[str], log_func=None, title: str = "旧进程") -> int:
    """先 SIGINT，再 SIGTERM，再 SIGKILL，清理残留进程。返回清理到的 pid 数。"""
    pids = _find_pids_by_patterns(patterns)
    if not pids:
        if log_func:
            log_func(f"[清理] {title}: 未发现残留进程。\n")
        return 0

    if log_func:
        log_func(f"[清理] {title}: 发现 {len(pids)} 个残留进程，准备清理：\n")
        for pid, cmd in sorted(pids.items()):
            log_func(f"  PID {pid}: {cmd[:180]}\n")

    stages = [
        (signal.SIGINT, 1.2, "SIGINT"),
        (signal.SIGTERM, 0.8, "SIGTERM"),
        (signal.SIGKILL, 0.3, "SIGKILL"),
    ]
    remaining = set(pids.keys())
    for sig, wait_sec, sig_name in stages:
        alive = []
        for pid in list(remaining):
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                remaining.discard(pid)
            except PermissionError:
                alive.append(pid)
            except Exception:
                remaining.discard(pid)

        if not alive:
            break

        if log_func:
            log_func(f"[清理] {title}: 发送 {sig_name} 给 {len(alive)} 个进程。\n")
        for pid in alive:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                remaining.discard(pid)
            except Exception as exc:
                if log_func:
                    log_func(f"[清理] PID {pid} 发送 {sig_name} 失败：{exc}\n")
        time.sleep(wait_sec)

    # 最终检查
    still_alive = []
    for pid in list(remaining):
        try:
            os.kill(pid, 0)
            still_alive.append(pid)
        except Exception:
            pass
    if log_func:
        if still_alive:
            log_func(f"[清理] {title}: 仍有进程未退出：{still_alive}。如果是权限问题，请手动 kill 或用 sudo。\n")
        else:
            log_func(f"[清理] {title}: 清理完成。\n")
    return len(pids)


DEFAULT_TOPICS = {
    "map": "/map",
    "amcl_pose": "/amcl_pose",
    "coverage_path": "/coverage_preview_path",
    "nav_plan": "/plan",
    "internal_camera": "/camera/image_color",
    "external_camera": "/external_cam/image",
    "tof": "/range_0",
    "initialpose": "/initialpose",
}


def qimage_from_rgb(rgb: np.ndarray) -> QImage:
    if rgb is None or rgb.size == 0:
        return QImage()
    if rgb.ndim == 2:
        rgb = np.dstack([rgb, rgb, rgb])
    rgb = np.ascontiguousarray(rgb[:, :, :3])
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def quat_to_yaw(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class ManagedProcess(QObject):
    log = pyqtSignal(str, str)
    state = pyqtSignal(str, str)

    def __init__(self, key: str, title: str, command: str, cwd: str):
        super().__init__()
        self.key = key
        self.title = title
        self.command = command
        self.cwd = cwd
        self.proc: Optional[subprocess.Popen] = None
        self.stopping = False

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.running():
            self.log.emit(self.key, f"[{self.title}] 已经在运行。\n")
            return
        self.stopping = False
        self.log.emit(self.key, f"\n========== 启动 {self.title} ==========\n$ {self.command}\n")
        try:
            self.proc = subprocess.Popen(
                self.command,
                shell=True,
                cwd=self.cwd if os.path.isdir(self.cwd) else None,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                preexec_fn=os.setsid,
                executable="/bin/bash",
            )
        except Exception as e:
            self.state.emit(self.key, "error")
            self.log.emit(self.key, f"[{self.title}] 启动失败：{e}\n")
            return
        self.state.emit(self.key, "running")
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()

    def _read_stdout(self):
        try:
            for line in self.proc.stdout:
                self.log.emit(self.key, line)
        except Exception as e:
            self.log.emit(self.key, f"[{self.title}] 日志读取异常：{e}\n")

    def _watch(self):
        rc = self.proc.wait()
        if self.stopping:
            self.state.emit(self.key, "stopped")
            self.log.emit(self.key, f"[{self.title}] 已停止，退出码={rc}\n")
        elif rc == 0:
            self.state.emit(self.key, "finished")
            self.log.emit(self.key, f"[{self.title}] 已结束。\n")
        else:
            self.state.emit(self.key, "error")
            self.log.emit(self.key, f"[{self.title}] 异常退出，退出码={rc}\n")

    def send(self, text: str):
        if not self.running() or self.proc.stdin is None:
            self.log.emit(self.key, f"[{self.title}] 未运行，无法发送输入。\n")
            return
        try:
            self.proc.stdin.write(text)
            self.proc.stdin.flush()
            self.log.emit(self.key, f"[{self.title}] 已发送输入：{text!r}\n")
        except Exception as e:
            self.log.emit(self.key, f"[{self.title}] 发送输入失败：{e}\n")

    def stop(self):
        # V2：停止进程不在 UI 主线程里等待，避免“停止全部”看起来没反应。
        threading.Thread(target=self._stop_impl, daemon=True).start()

    def _stop_impl(self):
        if not self.running():
            self.state.emit(self.key, "stopped")
            return
        self.stopping = True
        self.state.emit(self.key, "stopping")
        self.log.emit(self.key, f"[{self.title}] 正在停止...\n")

        pid = self.proc.pid
        try:
            os.killpg(os.getpgid(pid), signal.SIGINT)
        except Exception:
            try:
                self.proc.terminate()
            except Exception:
                pass

        deadline = time.time() + 2.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return
            time.sleep(0.05)

        self.log.emit(self.key, f"[{self.title}] SIGINT 未退出，发送 SIGTERM...\n")
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            try:
                self.proc.terminate()
            except Exception:
                pass

        deadline = time.time() + 1.5
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return
            time.sleep(0.05)

        self.log.emit(self.key, f"[{self.title}] SIGTERM 未退出，发送 SIGKILL...\n")
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


class RosWorker(QObject):
    map_signal = pyqtSignal(object)
    pose_signal = pyqtSignal(object)
    coverage_path_signal = pyqtSignal(object)
    nav_path_signal = pyqtSignal(object)
    image_signal = pyqtSignal(str, object)
    tof_signal = pyqtSignal(float)
    status_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, topics: Dict[str, str]):
        super().__init__()
        self.topics = dict(topics)
        self.pending_topics = dict(topics)
        self.need_recreate = True
        self.running = True
        self.node = None
        self.bridge = None
        self.initialpose_pub = None
        self.initialpose_pubs = []
        self.traj: List[Tuple[float, float]] = []

    @pyqtSlot(dict)
    def apply_topics(self, topics: Dict[str, str]):
        self.pending_topics = dict(topics)
        self.need_recreate = True

    @pyqtSlot(float, float, float)
    def publish_initial_pose(self, x: float, y: float, yaw: float):
        if self.node is None or not self.initialpose_pubs:
            self.status_signal.emit("ROS 未连接，无法通过 rclpy 发布初始位姿")
            return
        # V7：保持 V4 的地图逻辑不变，只增强 initialpose 发布。
        # 同时向 /initialpose、配置 topic、/amcl/initialpose 发布，避免 Nav2/AMCL 使用了不同命名空间。
        for _ in range(20):
            msg = PoseWithCovarianceStamped()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.header.frame_id = "map"
            msg.pose.pose.position.x = float(x)
            msg.pose.pose.position.y = float(y)
            msg.pose.pose.position.z = 0.0
            msg.pose.pose.orientation.x = 0.0
            msg.pose.pose.orientation.y = 0.0
            msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
            msg.pose.pose.orientation.w = math.cos(yaw / 2.0)
            cov = [0.0] * 36
            cov[0] = 0.25
            cov[7] = 0.25
            cov[35] = 0.0685
            msg.pose.covariance = cov
            for pub in list(self.initialpose_pubs):
                pub.publish(msg)
            time.sleep(0.05)
        self.status_signal.emit(
            f"已通过 rclpy 多 topic 连续发布 initialpose 20 次：x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}"
        )

    def stop(self):
        self.running = False

    def run(self):
        if ROS_IMPORT_ERROR is not None or rclpy is None:
            self.error_signal.emit(f"ROS Python 包导入失败：{ROS_IMPORT_ERROR}")
            return
        try:
            if not rclpy.ok():
                rclpy.init(args=None)
            self.node = Node("bpi_ui_node")
            self.bridge = CvBridge()
            self._create_interfaces(self.pending_topics)
            self.status_signal.emit("已连接")
            while self.running and rclpy.ok():
                if self.need_recreate:
                    self._recreate_node()
                    self._create_interfaces(self.pending_topics)
                    self.need_recreate = False
                    self.status_signal.emit("Topic 已更新")
                rclpy.spin_once(self.node, timeout_sec=0.05)
        except Exception as e:
            self.error_signal.emit(str(e))
        finally:
            try:
                if self.node is not None:
                    self.node.destroy_node()
            except Exception:
                pass

    def _recreate_node(self):
        try:
            if self.node is not None:
                self.node.destroy_node()
        except Exception:
            pass
        self.node = Node("bpi_ui_node")
        self.bridge = CvBridge()
        self.initialpose_pub = None
        self.initialpose_pubs = []

    def _create_interfaces(self, topics: Dict[str, str]):
        self.topics = dict(topics)
        n = self.node
        n.create_subscription(OccupancyGrid, topics["map"], self._map_cb, 1)
        n.create_subscription(PoseWithCovarianceStamped, topics["amcl_pose"], self._pose_cb, 10)
        n.create_subscription(RosPath, topics["coverage_path"], self._coverage_path_cb, 1)
        n.create_subscription(RosPath, topics["nav_plan"], self._nav_path_cb, 1)
        # V7：内置摄像头也做 topic 兼容。不同版本 robomaster_ros/相机节点可能使用不同 Image topic。
        # 只要其中一个 topic 有图像，就会显示到右侧“内置摄像头”。
        internal_candidates = []
        for topic_name in (
            topics.get("internal_camera", "/camera/image_color"),
            "/camera/image_color",
            "/camera/image_raw",
            "/camera/color/image_raw",
            "/image_raw",
            "/robomaster/camera/image_color",
            "/robomaster/camera/image_raw",
        ):
            if topic_name and topic_name not in internal_candidates:
                internal_candidates.append(topic_name)
        for topic_name in internal_candidates:
            n.create_subscription(Image, topic_name, lambda m, tn=topic_name: self._image_cb("internal", m), 1)

        # V2：外置摄像头 topic 兼容.
        # 你的 integrated 节点用 /external_cam/image，但有些 usb_cam 节点默认发 /image_raw 或 /usb_cam/image_raw。
        # UI 同时监听这些常见 Image topic，只要其中一个有图像就能显示。
        external_candidates = []
        for topic_name in (
            topics.get("external_camera", "/external_cam/image"),
            "/external_cam/image",
            "/usb_cam/image_raw",
            "/usb_cam_node/image_raw",
        ):
            if topic_name and topic_name not in external_candidates:
                external_candidates.append(topic_name)
        for topic_name in external_candidates:
            n.create_subscription(Image, topic_name, lambda m, tn=topic_name: self._image_cb("external", m), 1)

        n.create_subscription(Range, topics["tof"], self._tof_cb, 10)
        # V7：为 initialpose 建立多个 publisher。默认仍使用 /initialpose，不改变 V4 地图显示逻辑。
        initialpose_topics = []
        for t in (topics.get("initialpose", "/initialpose"), "/initialpose", "/amcl/initialpose"):
            if t and t not in initialpose_topics:
                initialpose_topics.append(t)
        self.initialpose_pubs = [
            n.create_publisher(PoseWithCovarianceStamped, t, 10)
            for t in initialpose_topics
        ]
        self.initialpose_pub = self.initialpose_pubs[0] if self.initialpose_pubs else None

    def _map_cb(self, msg: OccupancyGrid):
        w, h = msg.info.width, msg.info.height
        if w <= 0 or h <= 0:
            return
        data = np.array(msg.data, dtype=np.int16).reshape((h, w))
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[data < 0] = (62, 70, 82)
        img[(data >= 0) & (data < 50)] = (232, 236, 244)
        img[data >= 50] = (24, 28, 36)
        img = np.flipud(img)
        self.map_signal.emit({
            "image": img,
            "resolution": float(msg.info.resolution),
            "origin_x": float(msg.info.origin.position.x),
            "origin_y": float(msg.info.origin.position.y),
            "width": int(w),
            "height": int(h),
        })

    def _pose_cb(self, msg: PoseWithCovarianceStamped):
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        yaw = quat_to_yaw(msg.pose.pose.orientation)
        self.traj.append((x, y))
        self.traj = self.traj[-2500:]
        self.pose_signal.emit({"x": x, "y": y, "yaw": yaw, "traj": list(self.traj)})

    def _coverage_path_cb(self, msg: RosPath):
        self.coverage_path_signal.emit([(float(p.pose.position.x), float(p.pose.position.y)) for p in msg.poses])

    def _nav_path_cb(self, msg: RosPath):
        self.nav_path_signal.emit([(float(p.pose.position.x), float(p.pose.position.y)) for p in msg.poses])

    def _image_cb(self, name: str, msg: Image):
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.image_signal.emit(name, bgr[:, :, ::-1].copy())
        except Exception as e:
            self.status_signal.emit(f"{name} 图像转换失败：{e}")

    def _tof_cb(self, msg: Range):
        self.tof_signal.emit(float(msg.range) * 1000.0)


class MapView(QWidget):
    request_initial_pose = pyqtSignal(float, float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 280)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.map_img: Optional[QImage] = None
        self.map_info = None
        self.coverage_path: List[Tuple[float, float]] = []
        self.nav_path: List[Tuple[float, float]] = []
        self.traj: List[Tuple[float, float]] = []
        self.robot_pose: Optional[Tuple[float, float, float]] = None
        self.scale = 1.0
        self.base_scale = 1.0
        self.offset = QPointF(0, 0)
        self.user_zoomed = False
        self.pose_mode = False
        self.pose_start: Optional[QPointF] = None
        self.pose_current: Optional[QPointF] = None
        self.panning = False
        self.pan_last = QPointF(0, 0)
        self.show_coverage = True
        self.show_nav = True
        self.show_traj = True

    def set_map(self, info: dict):
        self.map_info = info
        self.map_img = qimage_from_rgb(info["image"])
        if not self.user_zoomed:
            self.fit_to_view()
        self.update()

    def set_pose(self, pose: dict):
        self.robot_pose = (pose["x"], pose["y"], pose["yaw"])
        self.traj = pose.get("traj", self.traj)
        self.update()

    def set_coverage_path(self, pts):
        self.coverage_path = list(pts)
        self.update()

    def set_nav_path(self, pts):
        self.nav_path = list(pts)
        self.update()

    def fit_to_view(self):
        if self.map_img is None or self.map_img.isNull():
            return
        margin = 24
        sx = (self.width() - 2 * margin) / max(1, self.map_img.width())
        sy = (self.height() - 2 * margin) / max(1, self.map_img.height())
        self.base_scale = max(0.05, min(sx, sy))
        self.scale = self.base_scale
        self.offset = QPointF(
            (self.width() - self.map_img.width() * self.scale) / 2.0,
            (self.height() - self.map_img.height() * self.scale) / 2.0,
        )
        self.user_zoomed = False
        self.update()

    def resizeEvent(self, e):
        if not self.user_zoomed:
            self.fit_to_view()
        super().resizeEvent(e)

    def world_to_pixel(self, x: float, y: float) -> QPointF:
        if not self.map_info:
            return QPointF(0, 0)
        res = self.map_info["resolution"]
        px = (x - self.map_info["origin_x"]) / res
        py = self.map_info["height"] - 1 - (y - self.map_info["origin_y"]) / res
        return QPointF(px, py)

    def pixel_to_world(self, p: QPointF) -> Tuple[float, float]:
        res = self.map_info["resolution"]
        x = p.x() * res + self.map_info["origin_x"]
        y = (self.map_info["height"] - 1 - p.y()) * res + self.map_info["origin_y"]
        return float(x), float(y)

    def pix_to_screen(self, p: QPointF) -> QPointF:
        return QPointF(self.offset.x() + p.x() * self.scale, self.offset.y() + p.y() * self.scale)

    def screen_to_pix(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self.offset.x()) / self.scale, (p.y() - self.offset.y()) / self.scale)

    def world_to_screen(self, x: float, y: float) -> QPointF:
        return self.pix_to_screen(self.world_to_pixel(x, y))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#08111f"))
        p.setPen(QPen(QColor("#14233a"), 1))
        for x in range(0, self.width(), 32):
            p.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), 32):
            p.drawLine(0, y, self.width(), y)
        if self.map_img is None or self.map_img.isNull():
            p.setPen(QColor("#9ca3af"))
            p.setFont(QFont("Arial", 15))
            p.drawText(self.rect(), Qt.AlignCenter, "等待 /map 地图数据...")
            return
        rect = QRectF(self.offset.x(), self.offset.y(), self.map_img.width() * self.scale, self.map_img.height() * self.scale)
        p.drawImage(rect, self.map_img)
        p.setPen(QPen(QColor("#334155"), 2))
        p.drawRect(rect)
        if self.show_coverage:
            self.draw_line(p, self.coverage_path, QColor("#22d3ee"), 2.4)
        if self.show_nav:
            self.draw_line(p, self.nav_path, QColor("#f59e0b"), 2.0)
        if self.show_traj:
            self.draw_line(p, self.traj, QColor("#a7f3d0"), 1.8)
        if self.robot_pose:
            self.draw_robot(p, *self.robot_pose)
        if self.pose_mode:
            p.setPen(QPen(QColor("#60a5fa"), 2, Qt.DashLine))
            if self.pose_start:
                p.drawEllipse(self.pose_start, 6, 6)
                if self.pose_current:
                    p.drawLine(self.pose_start, self.pose_current)
            p.setPen(QColor("#bfdbfe"))
            p.drawText(16, self.height() - 18, "2D 标定模式：按下并拖动，松开发送 /initialpose")
        self.draw_legend(p)

    def draw_line(self, p: QPainter, pts: List[Tuple[float, float]], color: QColor, width: float):
        if len(pts) < 2:
            return
        pen = QPen(color, width)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        last = self.world_to_screen(*pts[0])
        for xy in pts[1:]:
            cur = self.world_to_screen(*xy)
            p.drawLine(last, cur)
            last = cur

    def draw_robot(self, p: QPainter, x: float, y: float, yaw: float):
        c = self.world_to_screen(x, y)
        p.setBrush(QBrush(QColor("#10b981")))
        p.setPen(QPen(QColor("#ecfdf5"), 2))
        p.drawEllipse(c, 9, 9)
        end = QPointF(c.x() + math.cos(yaw) * 28, c.y() - math.sin(yaw) * 28)
        p.setPen(QPen(QColor("#ecfdf5"), 3))
        p.drawLine(c, end)
        a1, a2 = yaw + math.pi * 0.75, yaw - math.pi * 0.75
        q1 = QPointF(end.x() + math.cos(a1) * 10, end.y() - math.sin(a1) * 10)
        q2 = QPointF(end.x() + math.cos(a2) * 10, end.y() - math.sin(a2) * 10)
        p.setBrush(QBrush(QColor("#ecfdf5")))
        p.drawPolygon(QPolygonF([end, q1, q2]))

    def draw_legend(self, p: QPainter):
        p.setPen(QPen(QColor("#1e293b"), 1))
        p.setBrush(QBrush(QColor(15, 23, 42, 225)))
        p.drawRoundedRect(QRectF(14, 14, 190, 104), 12, 12)
        items = [("覆盖路径", "#22d3ee", len(self.coverage_path)), ("Nav2路径", "#f59e0b", len(self.nav_path)), ("实际轨迹", "#a7f3d0", len(self.traj)), ("机器人", "#10b981", 1 if self.robot_pose else 0)]
        y = 38
        p.setFont(QFont("Arial", 10))
        for name, color, n in items:
            p.setPen(QPen(QColor(color), 4))
            p.drawLine(28, y - 4, 50, y - 4)
            p.setPen(QColor("#e5e7eb"))
            p.drawText(60, y, f"{name}  {n}")
            y += 20

    def wheelEvent(self, e):
        if self.map_img is None:
            return
        old = self.scale
        factor = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.scale = max(self.base_scale * 0.4, min(self.scale * factor, self.base_scale * 20.0))
        m = QPointF(e.pos())
        before = (m - self.offset) / old
        self.offset = m - before * self.scale
        self.user_zoomed = True
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.pose_mode:
            self.pose_start = QPointF(e.pos())
            self.pose_current = QPointF(e.pos())
            self.update()
            return
        if e.button() in (Qt.LeftButton, Qt.RightButton, Qt.MiddleButton):
            self.panning = True
            self.pan_last = QPointF(e.pos())
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.pose_mode and self.pose_start is not None:
            self.pose_current = QPointF(e.pos())
            self.update()
            return
        if self.panning:
            cur = QPointF(e.pos())
            self.offset += cur - self.pan_last
            self.pan_last = cur
            self.user_zoomed = True
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.pose_mode and self.pose_start is not None:
            s, cur = self.pose_start, QPointF(e.pos())
            yaw = 0.0 if (cur - s).manhattanLength() < 6 else math.atan2(-(cur.y() - s.y()), cur.x() - s.x())
            x, y = self.pixel_to_world(self.screen_to_pix(s))
            self.request_initial_pose.emit(x, y, yaw)
            self.pose_start = None
            self.pose_current = None
            self.pose_mode = False
            self.setCursor(Qt.ArrowCursor)
            self.update()
            return
        self.panning = False
        self.setCursor(Qt.ArrowCursor)

    def set_pose_mode(self, on: bool):
        self.pose_mode = on
        self.pose_start = None
        self.pose_current = None
        self.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        self.update()


class StatusCard(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("StatusCard")
        self.dot = QLabel()
        self.dot.setFixedSize(12, 12)
        self.title = QLabel(title)
        self.title.setObjectName("CardTitle")
        self.state = QLabel("未启动")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.addWidget(self.dot)
        lay.addWidget(self.title, 1)
        lay.addWidget(self.state)
        self.set_state("stopped")

    def set_state(self, s: str):
        text, color = {"stopped": ("未启动", "#64748b"), "running": ("运行中", "#22c55e"), "stopping": ("停止中", "#f59e0b"), "finished": ("已结束", "#38bdf8"), "error": ("异常", "#ef4444")}.get(s, (s, "#64748b"))
        self.state.setText(text)
        self.dot.setStyleSheet(f"background:{color};border-radius:6px;")


class CameraPanel(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("CameraPanel")
        self.last = 0.0
        self.title = QLabel(title)
        self.title.setObjectName("SectionTitle")
        self.view = QLabel("等待图像...")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(240, 150)
        self.view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.view.setStyleSheet("background:#020617;border-radius:14px;color:#94a3b8;")
        self.fps = QLabel("FPS: --")
        self.fps.setObjectName("MutedText")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(self.title)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.fps)

    def update_image(self, rgb):
        now = time.time()
        if self.last > 0:
            self.fps.setText(f"FPS: {1.0 / max(1e-3, now - self.last):.1f}")
        self.last = now
        qimg = qimage_from_rgb(rgb)
        if not qimg.isNull():
            self.view.setPixmap(QPixmap.fromImage(qimg.scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))


class BPiMainWindow(QMainWindow):
    apply_topics_signal = pyqtSignal(dict)
    publish_initial_pose_signal = pyqtSignal(float, float, float)
    safe_log_signal = pyqtSignal(str, str)
    publish_pose_after_lifecycle_signal = pyqtSignal(float, float, float)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BPi - BottlePick AI V14")
        self.setMinimumSize(900, 620)
        self.resize(1280, 780)
        self.commands = dict(DEFAULT_COMMANDS)
        self.topics = dict(DEFAULT_TOPICS)
        self.processes: Dict[str, ManagedProcess] = {}
        self.sequence_steps = []
        self.sequence_idx = 0
        # V11：只有 BPi 主程序由 UI 启动后，才显示覆盖路径和 Nav2 /plan。
        # 这样 Nav2 刚启动时的旧 /plan 或其他节点残留路径不会误导用户，以为已经规划完成。
        self.bpi_visualization_enabled = False
        self.build_ui()
        # 后台线程统一通过 signal 回到主线程写日志/继续发布位姿，避免 Qt 跨线程崩溃。
        self.safe_log_signal.connect(self.append_log)
        self.publish_pose_after_lifecycle_signal.connect(self._publish_initial_pose_now)
        self.apply_style()
        self.init_ros()
        self.init_processes()
        self.seq_timer = QTimer(self)
        self.seq_timer.timeout.connect(self.sequence_tick)

    def build_ui(self):
        root_widget = QWidget()
        root = QVBoxLayout(root_widget)
        root.setContentsMargins(14, 14, 14, 14)
        header = QFrame()
        header.setObjectName("Header")
        h = QHBoxLayout(header)
        title_box = QVBoxLayout()
        title = QLabel("BPi")
        title.setObjectName("AppTitle")
        subtitle = QLabel("BottlePick AI · Robomaster ROS2 Autonomous Recycling Console")
        subtitle.setObjectName("MutedText")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        self.ros_status = QLabel("ROS: 初始化中")
        self.ros_status.setObjectName("Badge")
        self.tof_status = QLabel("ToF: -- mm")
        self.tof_status.setObjectName("Badge")
        h.addLayout(title_box, 1)
        h.addWidget(self.ros_status)
        h.addWidget(self.tof_status)
        root.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, 1)
        splitter.addWidget(self.left_panel())
        splitter.addWidget(self.center_panel())
        splitter.addWidget(self.right_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([365, 760, 400])
        self.setCentralWidget(root_widget)

    def left_panel(self):
        p = QFrame()
        p.setObjectName("Panel")
        lay = QVBoxLayout(p)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        title = QLabel("BPi 控制台")
        title.setObjectName("SectionTitle")
        lay.addWidget(title)

        # V4：左侧改成标签页，避免所有控件挤在一起。
        tabs = QTabWidget()
        tabs.setObjectName("LeftTabs")
        lay.addWidget(tabs, 1)

        # ---------- Tab 1: 运行 ----------
        run_tab = QWidget()
        run_lay = QVBoxLayout(run_tab)
        run_lay.setContentsMargins(8, 8, 8, 8)
        run_lay.setSpacing(10)

        grid = QGridLayout()
        btn_base = QPushButton("一键启动基础系统")
        btn_base.clicked.connect(self.start_base)
        btn_algo = QPushButton("启动 BPi 算法/规划")
        btn_algo.clicked.connect(lambda: self.start_process("bottlepick"))
        btn_g = QPushButton("开始任务  G")
        btn_g.setObjectName("PrimaryButton")
        btn_g.clicked.connect(self.send_g)
        btn_stop = QPushButton("停止全部")
        btn_stop.setObjectName("DangerButton")
        btn_stop.clicked.connect(self.stop_all)
        grid.addWidget(btn_base, 0, 0, 1, 2)
        grid.addWidget(btn_algo, 1, 0, 1, 2)
        grid.addWidget(btn_g, 2, 0)
        grid.addWidget(btn_stop, 2, 1)
        run_lay.addLayout(grid)

        self.cleanup_before_start_chk = QCheckBox("每次启动前先清理旧进程")
        self.cleanup_before_start_chk.setChecked(True)
        self.cleanup_before_start_chk.setToolTip("建议保持开启：上一次闪退后可能残留 Nav2、相机、雷达或 BPi 节点，导致 TF/topic/摄像头占用异常。")
        run_lay.addWidget(self.cleanup_before_start_chk)

        cleanup_btn = QPushButton("立即清理全部旧进程")
        cleanup_btn.clicked.connect(self.cleanup_all_stale_processes)
        run_lay.addWidget(cleanup_btn)

        self.auto_activate_amcl_chk = QCheckBox("Nav2 启动后自动激活 AMCL")
        self.auto_activate_amcl_chk.setChecked(True)
        self.auto_activate_amcl_chk.setToolTip("Nav2 启动后等待一段时间，自动执行 ros2 lifecycle set /map_server activate 和 /amcl activate，多次重试，避免 AMCL inactive 导致标定无效。")
        run_lay.addWidget(self.auto_activate_amcl_chk)

        activate_lifecycle_btn = QPushButton("立即激活 AMCL / map_server")
        activate_lifecycle_btn.clicked.connect(lambda: self.activate_nav2_lifecycle_async())
        run_lay.addWidget(activate_lifecycle_btn)

        rviz_btn = QPushButton("打开 RViz（备用）")
        rviz_btn.clicked.connect(lambda: self.start_process("rviz"))
        run_lay.addWidget(rviz_btn)

        s2 = QLabel("模块状态")
        s2.setObjectName("SectionTitle")
        run_lay.addWidget(s2)
        self.cards = {}
        for k, t in [("chassis", "底盘/机械臂/ToF"), ("lidar", "激光雷达"), ("external_camera", "外置摄像头"), ("nav2", "Nav2"), ("rviz", "RViz"), ("bottlepick", "BPi 主程序")]:
            c = StatusCard(t)
            self.cards[k] = c
            run_lay.addWidget(c)
        run_lay.addStretch(1)
        tabs.addTab(run_tab, "运行")

        # ---------- Tab 2: 标定 ----------
        pose_tab = QWidget()
        pose_lay = QVBoxLayout(pose_tab)
        pose_lay.setContentsMargins(8, 8, 8, 8)
        pose_lay.setSpacing(10)

        pose_help = QLabel("地图标定：点击“2D 标定模式”，在地图上按住并拖动方向，松开后发布 /initialpose。\n如果地图拖拽不生效，使用下方手动标定。")
        pose_help.setObjectName("MutedText")
        pose_help.setWordWrap(True)
        pose_lay.addWidget(pose_help)

        row = QHBoxLayout()
        self.pose_btn = QPushButton("2D 标定模式")
        self.pose_btn.setCheckable(True)
        self.pose_btn.clicked.connect(self.toggle_pose)
        fit_btn = QPushButton("地图居中")
        fit_btn.clicked.connect(self.map_view_fit)
        row.addWidget(self.pose_btn)
        row.addWidget(fit_btn)
        pose_lay.addLayout(row)

        pose_group = QGroupBox("手动 2D 标定")
        pose_form = QFormLayout(pose_group)
        self.manual_pose_x = QLineEdit("0.0")
        self.manual_pose_y = QLineEdit("0.0")
        self.manual_pose_yaw = QLineEdit("0.0")
        pose_form.addRow("x / m", self.manual_pose_x)
        pose_form.addRow("y / m", self.manual_pose_y)
        pose_form.addRow("yaw / rad", self.manual_pose_yaw)
        publish_pose_btn = QPushButton("可靠发布 /initialpose")
        publish_pose_btn.setObjectName("PrimaryButton")
        publish_pose_btn.clicked.connect(self.publish_manual_pose)
        pose_form.addRow(publish_pose_btn)
        pose_lay.addWidget(pose_group)

        pose_note = QLabel("V14 会在发布 /initialpose 前先尝试激活 /map_server 和 /amcl；如果 AMCL 仍为 inactive，标定消息虽然能 echo 到，但不会生效。")
        pose_note.setObjectName("MutedText")
        pose_note.setWordWrap(True)
        pose_lay.addWidget(pose_note)
        pose_lay.addStretch(1)
        tabs.addTab(pose_tab, "标定")

        # ---------- Tab 3: 设置 ----------
        settings_tab = QWidget()
        settings_lay = QVBoxLayout(settings_tab)
        settings_lay.setContentsMargins(8, 8, 8, 8)
        settings_lay.setSpacing(10)

        wd_group = QGroupBox("工作目录")
        wd_lay = QVBoxLayout(wd_group)
        self.workdir_edit = QLineEdit(DEFAULT_WORKDIR)
        workdir_row = QHBoxLayout()
        workdir_row.addWidget(self.workdir_edit, 1)
        browse_btn = QPushButton("选择")
        browse_btn.clicked.connect(self.choose_workdir)
        workdir_row.addWidget(browse_btn)
        wd_lay.addLayout(workdir_row)
        hint = QLabel("请选择 usb_cam_node.py 与 integrated_coverage_bottle_node_v36.py 所在目录；也可以在命令里写绝对路径。")
        hint.setObjectName("MutedText")
        hint.setWordWrap(True)
        wd_lay.addWidget(hint)
        settings_lay.addWidget(wd_group)

        topics = QGroupBox("Topic 设置")
        form = QFormLayout(topics)
        self.topic_edits = {}
        for k, v in self.topics.items():
            e = QLineEdit(v)
            self.topic_edits[k] = e
            form.addRow(k, e)
        b = QPushButton("应用 Topic")
        b.clicked.connect(self.apply_topics)
        form.addRow(b)
        settings_lay.addWidget(topics)

        cmd_group = QGroupBox("命令设置")
        cmd_lay = QVBoxLayout(cmd_group)
        self.cmd_edits = {}
        for k, cmd in self.commands.items():
            lab = QLabel(k)
            lab.setObjectName("MutedText")
            e = QPlainTextEdit(cmd)
            e.setMinimumHeight(48 if k != "bottlepick" else 96)
            e.setMaximumHeight(120 if k != "bottlepick" else 220)
            self.cmd_edits[k] = e
            rr = QHBoxLayout()
            st = QPushButton("启动")
            st.clicked.connect(lambda _, kk=k: self.start_process(kk))
            sp = QPushButton("停止")
            sp.clicked.connect(lambda _, kk=k: self.stop_process(kk))
            rr.addWidget(st)
            rr.addWidget(sp)
            cmd_lay.addWidget(lab)
            cmd_lay.addWidget(e)
            cmd_lay.addLayout(rr)

        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(cmd_group)
        settings_lay.addWidget(sc, 1)
        tabs.addTab(settings_tab, "设置")

        return p

    def center_panel(self):
        p = QFrame()
        p.setObjectName("Panel")
        lay = QVBoxLayout(p)
        top = QHBoxLayout()
        t = QLabel("地图 / 标定 / 路径 / 轨迹")
        t.setObjectName("SectionTitle")
        top.addWidget(t, 1)
        self.chk_cov = QCheckBox("覆盖路径")
        self.chk_cov.setChecked(True)
        self.chk_nav = QCheckBox("Nav2路径")
        self.chk_nav.setChecked(True)
        self.chk_traj = QCheckBox("实际轨迹")
        self.chk_traj.setChecked(True)
        self.chk_cov.stateChanged.connect(lambda v: self.toggle_layer("cov", v))
        self.chk_nav.stateChanged.connect(lambda v: self.toggle_layer("nav", v))
        self.chk_traj.stateChanged.connect(lambda v: self.toggle_layer("traj", v))
        top.addWidget(self.chk_cov)
        top.addWidget(self.chk_nav)
        top.addWidget(self.chk_traj)
        lay.addLayout(top)
        self.map_view = MapView()
        self.map_view.request_initial_pose.connect(self.publish_initial_pose_reliable)
        self.map_view.request_initial_pose.connect(self.on_map_pose_selected)
        lay.addWidget(self.map_view, 1)
        self.pose_info = QLabel("位姿：--")
        self.pose_info.setObjectName("MutedText")
        lay.addWidget(self.pose_info)
        return p

    def right_panel(self):
        p = QFrame()
        p.setObjectName("Panel")
        lay = QVBoxLayout(p)
        self.internal_cam = CameraPanel("内置摄像头 · 夹取识别")
        self.external_cam = CameraPanel("外置摄像头 · 竖瓶识别")
        lay.addWidget(self.internal_cam, 1)
        lay.addWidget(self.external_cam, 1)
        tabs = QTabWidget()
        self.all_log = QTextEdit()
        self.all_log.setReadOnly(True)
        self.bpi_log = QTextEdit()
        self.bpi_log.setReadOnly(True)
        tabs.addTab(self.all_log, "全部日志")
        tabs.addTab(self.bpi_log, "BPi日志")
        lay.addWidget(tabs, 1)
        return p

    def init_ros(self):
        self.ros_thread = QThread()
        self.ros_worker = RosWorker(self.topics)
        self.ros_worker.moveToThread(self.ros_thread)
        self.ros_thread.started.connect(self.ros_worker.run)
        self.ros_worker.map_signal.connect(self.map_view.set_map)
        self.ros_worker.pose_signal.connect(self.on_pose)
        self.ros_worker.coverage_path_signal.connect(self.on_coverage_path)
        self.ros_worker.nav_path_signal.connect(self.on_nav_path)
        self.ros_worker.image_signal.connect(self.on_image)
        self.ros_worker.tof_signal.connect(lambda mm: self.tof_status.setText(f"ToF: {mm:.0f} mm"))
        self.ros_worker.status_signal.connect(lambda s: self.ros_status.setText(f"ROS: {s}"))
        self.ros_worker.error_signal.connect(self.on_ros_error)
        self.apply_topics_signal.connect(self.ros_worker.apply_topics)
        self.publish_initial_pose_signal.connect(self.ros_worker.publish_initial_pose)
        self.ros_thread.start()

    def init_processes(self):
        for k, t in [("chassis", "底盘/机械臂/ToF"), ("lidar", "激光雷达"), ("external_camera", "外置摄像头"), ("nav2", "Nav2"), ("rviz", "RViz"), ("bottlepick", "BPi主程序")]:
            mp = ManagedProcess(k, t, self.commands[k], self.workdir_edit.text().strip())
            mp.log.connect(self.append_log)
            mp.state.connect(self.process_state)
            self.processes[k] = mp

    def choose_workdir(self):
        directory = QFileDialog.getExistingDirectory(self, "选择项目工作目录", self.workdir_edit.text().strip() or os.getcwd())
        if directory:
            self.workdir_edit.setText(directory)
            self.refresh_commands()
            self.append_log("ui", f"[UI] 工作目录已设置为：{directory}\n")

    def refresh_commands(self):
        cwd = self.workdir_edit.text().strip() or DEFAULT_WORKDIR
        for k, e in self.cmd_edits.items():
            cmd = e.toPlainText().strip()
            self.commands[k] = cmd
            self.processes[k].command = cmd
            self.processes[k].cwd = cwd

        # V3：启动前给出更直接的文件提示，避免因为 cwd 不对导致外置相机“异常”。
        for script_name in ("usb_cam_node.py", "integrated_coverage_bottle_node_v36.py"):
            if script_name in self.commands.get("external_camera", "") or script_name in self.commands.get("bottlepick", ""):
                candidate = os.path.join(cwd, script_name)
                if not os.path.exists(candidate):
                    self.append_log("ui", f"[UI][提示] 当前工作目录下未找到 {script_name}: {candidate}。如果启动失败，请修改工作目录或命令为绝对路径。\n")

    def clear_runtime_visuals(self):
        """V11：清空运行期路径/轨迹显示，避免上一次闪退或旧 topic 造成误判。"""
        try:
            self.map_view.set_coverage_path([])
            self.map_view.set_nav_path([])
            self.map_view.traj = []
            self.map_view.update()
        except Exception:
            pass
        self.append_log("ui", "[UI] 已清空覆盖路径、Nav2路径和轨迹显示。\n")

    def on_coverage_path(self, pts):
        """只在 BPi 主程序启动后显示覆盖路径。"""
        if self.bpi_visualization_enabled:
            self.map_view.set_coverage_path(pts)

    def on_nav_path(self, pts):
        """只在 BPi 主程序启动后显示 /plan，避免 Nav2 启动阶段旧路径误显示。"""
        if self.bpi_visualization_enabled:
            self.map_view.set_nav_path(pts)

    def start_base(self):
        self.refresh_commands()
        self.bpi_visualization_enabled = False
        self.clear_runtime_visuals()
        if getattr(self, "cleanup_before_start_chk", None) is None or self.cleanup_before_start_chk.isChecked():
            self.append_log("ui", "[UI] 一键启动前先清理所有旧进程，避免上一次闪退残留节点影响 TF/topic。\n")
            self.cleanup_all_stale_processes()
        # V8：启动间隔加大，避免底盘、雷达、Nav2 同时抢资源，导致 TF 树/传感器树没建起来。
        # delay_ms 表示“启动该模块前等待多久”。第一个模块 chassis 立即启动；
        # 后续模块分别在前一个模块启动后等待足够时间再启动。
        self.seq_timer.stop()
        self.sequence_steps = [
            ("chassis", 0),              # 立即启动底盘/机械臂/ToF
            ("lidar", 10000),           # 底盘启动后等待 10s 再启动雷达
            ("external_camera", 8000),  # 雷达启动后等待 8s 再启动外置相机
            ("nav2", 15000),            # 外置相机启动后等待 15s 再启动 Nav2
        ]
        self.sequence_idx = 0
        self.append_log(
            "ui",
            "[UI] 慢速顺序启动：底盘 -> 等10s -> 雷达 -> 等8s -> 外置相机 -> 等15s -> Nav2。\n"
        )
        self.sequence_tick()

    def sequence_tick(self):
        if self.sequence_idx >= len(self.sequence_steps):
            self.seq_timer.stop()
            self.append_log(
                "ui",
                "[UI] 基础系统命令已全部发送。若勾选自动激活，UI 会继续尝试激活 AMCL；等日志出现 AMCL active 后再标定。\n"
            )
            return

        k, delay_before_ms = self.sequence_steps[self.sequence_idx]
        if delay_before_ms > 0:
            self.append_log("ui", f"[UI] 等待 {delay_before_ms / 1000.0:.1f}s 后启动 {k}...\n")

        self.start_process(k)
        self.sequence_idx += 1

        if self.sequence_idx < len(self.sequence_steps):
            next_key, next_delay_ms = self.sequence_steps[self.sequence_idx]
            self.append_log("ui", f"[UI] 下一个模块 {next_key} 将在 {next_delay_ms / 1000.0:.1f}s 后启动。\n")
            self.seq_timer.start(next_delay_ms)
        else:
            self.seq_timer.start(500)

    def cleanup_stale_process_for_key(self, k: str):
        patterns = STALE_PROCESS_PATTERNS.get(k, [])
        if not patterns:
            return
        title = {
            "chassis": "底盘/机械臂/ToF",
            "lidar": "激光雷达",
            "external_camera": "外置摄像头",
            "nav2": "Nav2",
            "rviz": "RViz",
            "bottlepick": "BPi 主程序",
        }.get(k, k)
        cleanup_stale_processes(
            patterns,
            log_func=lambda text: self.append_log("ui", text),
            title=title,
        )

    def cleanup_all_stale_processes(self):
        # 停止还没执行完的一键启动序列，避免清理后定时器又拉起旧步骤。
        try:
            self.seq_timer.stop()
        except Exception:
            pass

        all_patterns = []
        for key in ["bottlepick", "rviz", "nav2", "external_camera", "lidar", "chassis"]:
            all_patterns.extend(STALE_PROCESS_PATTERNS.get(key, []))
        # 去重但保持顺序
        seen = set()
        unique_patterns = []
        for pat in all_patterns:
            if pat not in seen:
                seen.add(pat)
                unique_patterns.append(pat)

        cleanup_stale_processes(
            unique_patterns,
            log_func=lambda text: self.append_log("ui", text),
            title="全部 BPi/ROS 残留进程",
        )
        for k in self.cards:
            if not self.processes.get(k) or not self.processes[k].running():
                self.cards[k].set_state("stopped")

    def start_process(self, k: str):
        self.refresh_commands()

        # V10：BPi 主程序启动前先检查脚本是否存在，避免命令目录错误时看起来像 UI 闪退。
        if k == "bottlepick":
            cwd = self.workdir_edit.text().strip() or DEFAULT_WORKDIR
            script_path = os.path.join(cwd, "integrated_coverage_bottle_node_v36.py")
            if "integrated_coverage_bottle_node_v36.py" in self.commands.get("bottlepick", "") and not os.path.exists(script_path):
                self.append_log("ui", f"[UI][错误] 当前工作目录下找不到 integrated_coverage_bottle_node_v36.py: {script_path}\n")
                QMessageBox.warning(self, "找不到 BPi 主程序", f"当前工作目录下找不到：\n{script_path}\n\n请在 设置 → 工作目录 中选择 integrated_coverage_bottle_node_v36.py 所在目录，或把命令改成绝对路径。")
                return

        if k == "bottlepick":
            # V11：启动 BPi 时不再自动清理旧 BPi 进程。
            # 原因：某些调试环境下，清理逻辑可能误伤 UI 或父 shell，表现为点击“启动 BPi 算法/规划”后 UI 闪退。
            # 旧进程应在“一键启动基础系统”前统一清理；如果需要手动清理，可点击“立即清理全部旧进程”。
            self.bpi_visualization_enabled = True
            self.clear_runtime_visuals()
            self.append_log("ui", "[UI] 正在启动 BPi 主程序；从现在开始显示覆盖路径和 Nav2路径。\n")
            self.processes[k].start()
            return

        if getattr(self, "cleanup_before_start_chk", None) is None or self.cleanup_before_start_chk.isChecked():
            self.cleanup_stale_process_for_key(k)
        self.processes[k].start()
        if k == "nav2" and getattr(self, "auto_activate_amcl_chk", None) is not None and self.auto_activate_amcl_chk.isChecked():
            self.append_log("ui", "[UI] Nav2 已启动，18 秒后自动尝试激活 /map_server 和 /amcl。\n")
            QTimer.singleShot(18000, lambda: self.activate_nav2_lifecycle_async())

    def stop_process(self, k: str):
        self.processes[k].stop()

    def stop_all(self):
        self.bpi_visualization_enabled = False
        self.clear_runtime_visuals()
        # V2：停止基础系统启动序列，避免点了停止后定时器继续启动后续进程。
        try:
            self.seq_timer.stop()
            self.sequence_steps = []
            self.sequence_idx = 0
        except Exception:
            pass
        self.append_log("ui", "[UI] 已发送停止全部请求，进程会依次收到 SIGINT/SIGTERM/SIGKILL。\n")
        for k in ["bottlepick", "rviz", "nav2", "external_camera", "lidar", "chassis"]:
            if k in self.cards:
                self.cards[k].set_state("stopping")
            self.stop_process(k)
        # 再延迟做一次残留清理，处理 launch 父进程退出但子节点仍残留的情况。
        QTimer.singleShot(4500, self.cleanup_all_stale_processes)

    def send_g(self):
        if not self.processes["bottlepick"].running():
            QMessageBox.warning(self, "BPi 未启动", "请先启动 BPi 算法/规划，路线规划完成后再发送 G。")
            return
        self.processes["bottlepick"].send("G\n")
        self.append_log("ui", "[UI] 已向 BPi 主程序发送 G。\n")

    def apply_topics(self):
        self.topics = {k: e.text().strip() for k, e in self.topic_edits.items()}
        self.apply_topics_signal.emit(dict(self.topics))
        self.append_log("ui", "[UI] 已应用 Topic 设置。\n")

    def map_view_fit(self):
        self.map_view.fit_to_view()

    def toggle_pose(self, checked: bool):
        if checked and getattr(self.map_view, "map_info", None) is None:
            QMessageBox.information(self, "等待地图", "当前 UI 还没有收到 /map。可以先等 Nav2/map_server 启动完成，或者用左侧手动 2D 标定发布 /initialpose。")
        self.map_view.set_pose_mode(checked)
        self.append_log("ui", "[UI] 2D 标定模式开启：在地图上按下并拖动，松开发送 /initialpose。\n" if checked else "[UI] 2D 标定模式关闭。\n")

    def activate_nav2_lifecycle_async(self, publish_pose_after: Optional[Tuple[float, float, float]] = None):
        """后台多次激活 map_server / amcl。AMCL inactive 时 /initialpose 能 echo 到但不会生效。"""
        cwd = self.workdir_edit.text().strip() or DEFAULT_WORKDIR

        def lifecycle_get(node_name: str) -> str:
            try:
                res = subprocess.run(
                    ["ros2", "lifecycle", "get", node_name],
                    cwd=cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=6.0,
                )
                return (res.stdout or "").strip()
            except Exception as exc:
                return f"ERROR: {exc}"

        def lifecycle_set(node_name: str, transition: str) -> str:
            try:
                res = subprocess.run(
                    ["ros2", "lifecycle", "set", node_name, transition],
                    cwd=cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=10.0,
                )
                return (res.stdout or "").strip()
            except Exception as exc:
                return f"ERROR: {exc}"

        def ensure_active(node_name: str):
            state = lifecycle_get(node_name)
            self.safe_log_signal.emit("ui", f"[UI][LIFECYCLE] {node_name} 当前状态：{state}\n")
            low = state.lower()
            if "active" in low and "inactive" not in low:
                return True
            if "unconfigured" in low or "[1]" in low:
                out = lifecycle_set(node_name, "configure")
                self.safe_log_signal.emit("ui", f"[UI][LIFECYCLE] {node_name} configure：{out}\n")
                time.sleep(1.5)
            # inactive [2] 时需要 activate；有时第一次会不生效，所以外层会重试。
            out = lifecycle_set(node_name, "activate")
            self.safe_log_signal.emit("ui", f"[UI][LIFECYCLE] {node_name} activate：{out}\n")
            time.sleep(1.5)
            state2 = lifecycle_get(node_name)
            self.safe_log_signal.emit("ui", f"[UI][LIFECYCLE] {node_name} 激活后状态：{state2}\n")
            low2 = state2.lower()
            return ("active" in low2 and "inactive" not in low2)

        def worker():
            self.safe_log_signal.emit("ui", "[UI] 开始激活 Nav2 生命周期：先 map_server，后 amcl，最多重试 4 轮。\n")
            map_ok = False
            amcl_ok = False
            for attempt in range(1, 5):
                self.safe_log_signal.emit("ui", f"[UI][LIFECYCLE] 第 {attempt}/4 轮激活，必要时等待 4 秒后重试。\n")
                map_ok = ensure_active("/map_server")
                time.sleep(2.0)
                amcl_ok = ensure_active("/amcl")
                if map_ok and amcl_ok:
                    self.safe_log_signal.emit("ui", "[UI][LIFECYCLE] /map_server 与 /amcl 已 active，可以进行 2D 标定。\n")
                    break
                time.sleep(4.0)
            if not (map_ok and amcl_ok):
                self.safe_log_signal.emit("ui", "[UI][LIFECYCLE][WARN] 多次激活后仍未确认 active。请在终端检查：ros2 lifecycle get /amcl。\n")

            if publish_pose_after is not None:
                # 激活完成后再回到主线程发布 initialpose。
                x, y, yaw = publish_pose_after
                self.publish_pose_after_lifecycle_signal.emit(float(x), float(y), float(yaw))

        threading.Thread(target=worker, daemon=True).start()

    def _publish_initial_pose_now(self, x: float, y: float, yaw: float):
        """真正发布 initialpose；由主线程调用，避免跨线程直接操作 UI。"""
        self.publish_initial_pose_signal.emit(float(x), float(y), float(yaw))
        self.publish_initial_pose_cli(float(x), float(y), float(yaw))
        self.publish_initial_pose_service(float(x), float(y), float(yaw))

    def publish_initial_pose_reliable(self, x: float, y: float, yaw: float):
        """V14：发布标定前先确保 AMCL active；否则 /initialpose 能 echo 到但不会生效。"""
        if getattr(self, "auto_activate_amcl_chk", None) is not None and self.auto_activate_amcl_chk.isChecked():
            self.append_log("ui", "[UI] 标定前先自动激活 /map_server 和 /amcl；激活完成后再发布 /initialpose。\n")
            self.activate_nav2_lifecycle_async(publish_pose_after=(float(x), float(y), float(yaw)))
        else:
            self._publish_initial_pose_now(float(x), float(y), float(yaw))

    def publish_initial_pose_cli(self, x: float, y: float, yaw: float):
        configured_topic = self.topic_edits.get("initialpose").text().strip() if hasattr(self, "topic_edits") and "initialpose" in self.topic_edits else "/initialpose"
        topics = []
        for t in (configured_topic, "/initialpose", "/amcl/initialpose"):
            if t and t not in topics:
                topics.append(t)

        z = math.sin(yaw / 2.0)
        w = math.cos(yaw / 2.0)
        cov = [0.0] * 36
        cov[0] = 0.25
        cov[7] = 0.25
        cov[35] = 0.0685

        # V12：不要再手写一长串 YAML 大括号。
        # V11 这里多了一个右花括号，ros2 topic pub 会报：
        # parser.ParserError: expected '<document start>', but found '}'
        # JSON 是 YAML 的合法子集，用 json.dumps 生成后 ros2 CLI 可以稳定解析。
        msg_dict = {
            "header": {"frame_id": "map"},
            "pose": {
                "pose": {
                    "position": {"x": float(x), "y": float(y), "z": 0.0},
                    "orientation": {"x": 0.0, "y": 0.0, "z": float(z), "w": float(w)},
                },
                "covariance": cov,
            },
        }
        msg = json.dumps(msg_dict, ensure_ascii=False)

        def worker():
            # V7：不要再用 2 秒 timeout 过早杀掉 ros2 topic pub。
            # ROS2 topic discovery 有时需要几秒，尤其 Nav2/AMCL 刚启动时。这里每个 topic 保持 8 秒、10Hz 连续发布。
            # 这样 ros2 topic echo /initialpose 更容易看到消息，AMCL 也更容易接收到。
            for topic in topics:
                cmd = [
                    "ros2", "topic", "pub", "-r", "10",
                    topic,
                    "geometry_msgs/msg/PoseWithCovarianceStamped",
                    msg,
                ]
                self.safe_log_signal.emit("ui", f"[UI] 开始连续发布 initialpose 到 {topic}，持续约 8 秒。\n")
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=self.workdir_edit.text().strip() or DEFAULT_WORKDIR,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        preexec_fn=os.setsid,
                    )
                    time.sleep(8.0)
                    if proc.poll() is None:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                        except Exception:
                            proc.terminate()
                    try:
                        out, _ = proc.communicate(timeout=1.5)
                    except Exception:
                        out = ""
                    self.safe_log_signal.emit("ui", f"[UI] initialpose 发布结束：{topic}，退出码={proc.returncode}\n")
                    if out:
                        self.safe_log_signal.emit("ui", out[-1200:] + ("\n" if not out.endswith("\n") else ""))
                except Exception as e:
                    self.safe_log_signal.emit("ui", f"[UI][WARN] ros2 topic pub 发布 {topic} 失败：{e}\n")

        threading.Thread(target=worker, daemon=True).start()

    def publish_initial_pose_service(self, x: float, y: float, yaw: float):
        """V7：额外尝试 Nav2 AMCL 的 set_initial_pose 服务。若服务不存在会快速超时，不影响 topic 发布。"""
        z = math.sin(yaw / 2.0)
        w = math.cos(yaw / 2.0)
        cov = [0.0] * 36
        cov[0] = 0.25
        cov[7] = 0.25
        cov[35] = 0.0685

        req_dict = {
            "pose": {
                "header": {"frame_id": "map"},
                "pose": {
                    "pose": {
                        "position": {"x": float(x), "y": float(y), "z": 0.0},
                        "orientation": {"x": 0.0, "y": 0.0, "z": float(z), "w": float(w)},
                    },
                    "covariance": cov,
                },
            }
        }
        req = json.dumps(req_dict, ensure_ascii=False)
        services = ["/set_initial_pose", "/amcl/set_initial_pose"]

        def worker():
            for srv in services:
                cmd = [
                    "timeout", "5.0",
                    "ros2", "service", "call",
                    srv,
                    "nav2_msgs/srv/SetInitialPose",
                    req,
                ]
                try:
                    res = subprocess.run(cmd, cwd=self.workdir_edit.text().strip() or DEFAULT_WORKDIR,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, timeout=6.0)
                    if res.returncode == 0:
                        self.safe_log_signal.emit("ui", f"[UI] set_initial_pose 服务调用成功：{srv}\n")
                    else:
                        self.safe_log_signal.emit("ui", f"[UI][INFO] set_initial_pose 服务未成功或不存在：{srv}，退出码={res.returncode}\n")
                except Exception as e:
                    self.safe_log_signal.emit("ui", f"[UI][INFO] set_initial_pose 服务调用跳过：{srv}，{e}\n")

        threading.Thread(target=worker, daemon=True).start()

    def publish_manual_pose(self):
        try:
            x = float(self.manual_pose_x.text().strip())
            y = float(self.manual_pose_y.text().strip())
            yaw = float(self.manual_pose_yaw.text().strip())
        except Exception:
            QMessageBox.warning(self, "输入错误", "x、y、yaw 必须是数字。yaw 单位是 rad，常用范围 -3.1416 到 3.1416。")
            return
        self.publish_initial_pose_reliable(x, y, yaw)
        self.append_log("ui", f"[UI] 手动可靠发布 /initialpose：x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad。\n")

    def on_map_pose_selected(self, x: float, y: float, yaw: float):
        # 地图拖拽标定完成后同步到手动输入框，并让按钮状态恢复。
        try:
            self.manual_pose_x.setText(f"{x:.3f}")
            self.manual_pose_y.setText(f"{y:.3f}")
            self.manual_pose_yaw.setText(f"{yaw:.3f}")
            self.pose_btn.setChecked(False)
        except Exception:
            pass
        self.append_log("ui", f"[UI] 地图拖拽发布 /initialpose：x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} rad。\n")

    def toggle_layer(self, layer, v):
        on = v == Qt.Checked
        if layer == "cov":
            self.map_view.show_coverage = on
        elif layer == "nav":
            self.map_view.show_nav = on
        else:
            self.map_view.show_traj = on
        self.map_view.update()

    def append_log(self, key: str, text: str):
        self.all_log.moveCursor(QTextCursor.End)
        self.all_log.insertPlainText(text)
        self.all_log.moveCursor(QTextCursor.End)
        if key == "bottlepick" or "integrated_coverage_bottle_node" in text or "[DROP_TOF]" in text:
            self.bpi_log.moveCursor(QTextCursor.End)
            self.bpi_log.insertPlainText(text)
            self.bpi_log.moveCursor(QTextCursor.End)

    def process_state(self, k, state):
        if k in self.cards:
            self.cards[k].set_state(state)

    def on_pose(self, pose):
        self.map_view.set_pose(pose)
        self.pose_info.setText(f"位姿：x={pose['x']:.2f} m, y={pose['y']:.2f} m, yaw={pose['yaw']:.2f} rad；轨迹点={len(pose.get('traj', []))}")

    def on_image(self, name, rgb):
        if name == "internal":
            self.internal_cam.update_image(rgb)
        else:
            self.external_cam.update_image(rgb)

    def on_ros_error(self, text):
        self.ros_status.setText("ROS: 异常")
        self.append_log("ui", f"[ROS ERROR] {text}\n")
        QMessageBox.critical(self, "ROS 初始化失败", text)

    def apply_style(self):
        self.setStyleSheet("""
        QMainWindow,QWidget{background:#070b16;color:#e5e7eb;font-family:'Microsoft YaHei','Noto Sans CJK SC',Arial;font-size:13px;}
        QFrame#Header,QFrame#Panel{background:#0f172a;border:1px solid #1e293b;border-radius:18px;}
        QFrame#StatusCard,QFrame#CameraPanel{background:#111827;border:1px solid #1f2937;border-radius:14px;}
        QLabel#AppTitle{font-size:34px;font-weight:800;color:#38bdf8;}
        QLabel#SectionTitle{font-size:16px;font-weight:700;color:#f8fafc;margin-top:4px;margin-bottom:4px;}
        QLabel#MutedText{color:#94a3b8;}
        QLabel#Badge{background:#111827;border:1px solid #334155;border-radius:12px;padding:7px 11px;color:#cbd5e1;}
        QLabel#CardTitle{font-weight:600;color:#e5e7eb;}
        QPushButton{background:#1e293b;border:1px solid #334155;border-radius:11px;padding:9px 12px;color:#e5e7eb;font-weight:600;}
        QPushButton:hover{background:#334155;} QPushButton:checked{background:#2563eb;border-color:#60a5fa;}
        QPushButton#PrimaryButton{background:#0284c7;border-color:#38bdf8;color:#f0f9ff;} QPushButton#DangerButton{background:#7f1d1d;border-color:#ef4444;}
        QLineEdit,QPlainTextEdit,QTextEdit{background:#020617;border:1px solid #243244;border-radius:10px;padding:7px;color:#e5e7eb;selection-background-color:#2563eb;}
        QGroupBox{border:1px solid #243244;border-radius:14px;margin-top:12px;padding:10px;color:#cbd5e1;font-weight:700;} QGroupBox::title{subcontrol-origin:margin;subcontrol-position:top left;padding:0 8px;}
        QTabWidget::pane{border:1px solid #243244;border-radius:12px;background:#020617;} QTabBar::tab{background:#111827;border:1px solid #243244;padding:8px 12px;border-top-left-radius:10px;border-top-right-radius:10px;} QTabBar::tab:selected{background:#1e293b;color:#38bdf8;} QTabWidget#LeftTabs QTabBar::tab{min-width:72px;padding:9px 14px;}
        QCheckBox{color:#cbd5e1;spacing:6px;}
        """)

    def closeEvent(self, event):
        reply = QMessageBox.question(self, "退出 BPi", "是否同时停止由 BPi UI 启动的所有进程？", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.Yes)
        if reply == QMessageBox.Cancel:
            event.ignore()
            return
        if reply == QMessageBox.Yes:
            self.stop_all()
        try:
            self.ros_worker.stop()
            self.ros_thread.quit()
            self.ros_thread.wait(1500)
        except Exception:
            pass
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("BPi - BottlePick AI")
    win = BPiMainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
