import cv2
import numpy as np
import matplotlib.pyplot as plt

def preview_f2c_polygon(pgm_path, kernel_size=3, erosion_pixels=1, epsilon_ratio=0.020):
    # 1. 读取 PGM 地图
    img = cv2.imread(pgm_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"❌ 找不到文件: {pgm_path}")
        return

    # 2. 二值化 (保留白色可行走区域)
    _, binary = cv2.threshold(img, 250, 255, cv2.THRESH_BINARY)

    # 3. 形态学滤波 (动态调整核大小)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

    # 4. 安全半径腐蚀 (往里缩)
    if erosion_pixels > 0:
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                                 (2 * erosion_pixels + 1, 2 * erosion_pixels + 1))
        binary = cv2.erode(binary, kernel_erode)

    # 5. 寻找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("❌ 提取失败：参数过于激进，地图全变黑了！")
        return

    areas = [cv2.contourArea(c) for c in contours]
    max_idx = np.argmax(areas)
    outer_contour = contours[max_idx]

    # ========================================================
    # 🌟 新增绝招：使用最大轮廓制作“掩膜”，抹除房间外的一切！
    # ========================================================
    clean_mask = np.zeros_like(binary) # 创建一张全黑的画布
    cv2.drawContours(clean_mask, [outer_contour], -1, 255, cv2.FILLED) # 把主房间内部涂成纯白
    binary = cv2.bitwise_and(binary, clean_mask) # 原始二值图和掩膜做“与”运算，外部白点瞬间消失！
    # ========================================================
    save_path = 'my_map_fixed.pgm'
    cv2.imwrite(save_path, binary)
    print(f"✅ 完美的黑白地图已保存至: {save_path}")

    # 6. 多边形拟合 (用红线画出来的最终给 f2c 的边界)
    epsilon = epsilon_ratio * cv2.arcLength(outer_contour, True)
    approx = cv2.approxPolyDP(outer_contour, epsilon, True)
    

    # ================= 可视化部分 =================
    plt.figure(figsize=(14, 6))

    # 左图：原始地图
    plt.subplot(1, 2, 1)
    plt.title("1. Original Map")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    # 右图：处理后的纯黑白二值化掩膜图
    plt.subplot(1, 2, 2)
    plt.title(f"2. Pure Black & White Mask")
    
    # 直接使用灰度模式显示 binary 图像，不叠加任何彩色线条和点
    plt.imshow(binary, cmap='gray')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    # 你可以在这里疯狂修改参数，直到右图中的红色多边形完美穿过那两个箱子！
    preview_f2c_polygon(
        pgm_path='my_map.pgm', 
        kernel_size=7,       # 把之前的 7 改成了 3
        erosion_pixels=1,    # 控制机器人安全缩进的像素数
        epsilon_ratio=0.050  # 控制多边形的平滑度 (越大越方正，越小细节越多)
    )