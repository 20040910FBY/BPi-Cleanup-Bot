import cv2
import numpy as np
import matplotlib.pyplot as plt

def preview_f2c_polygon(pgm_path, kernel_size=3, erosion_pixels=5, epsilon_ratio=0.020):
    # 1. 读取 PGM 地图
    img = cv2.imread(pgm_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"❌ 找不到文件: {pgm_path}")
        return

    # 2. 二值化 (保留白色可行走区域)
    _, binary = cv2.threshold(img, 250, 255, cv2.THRESH_BINARY)

    # 3. 形态学滤波 (仅做基础降噪，去除零星飞点)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

    # ❌ 删除了这里的全局腐蚀代码，防止障碍物变大

    # 4. 寻找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("❌ 提取失败：参数过于激进，地图全变黑了！")
        return

    areas = [cv2.contourArea(c) for c in contours]
    max_idx = np.argmax(areas)
    outer_contour = contours[max_idx]

    # ========================================================
    # 🌟 核心神技：只收缩外边界，不改变中间障碍物！
    # ========================================================
    clean_mask = np.zeros_like(binary) # 创建一张全黑的画布
    cv2.drawContours(clean_mask, [outer_contour], -1, 255, cv2.FILLED) # 把主房间内部涂成纯白（此时掩膜里没有障碍物的洞）

    # 💡 仅仅对这个“实心的房间掩膜”进行腐蚀（外边界往里缩）
    if erosion_pixels > 0:
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                                 (2 * erosion_pixels + 1, 2 * erosion_pixels + 1))
        clean_mask = cv2.erode(clean_mask, kernel_erode)

    # 💡 原始二值图（带有原本大小的障碍物）和 缩小后的掩膜 做“与”运算
    # 结果：房间外围被缩小后的掩膜裁切了，而内部的障碍物依然保持最原始的大小！
    binary = cv2.bitwise_and(binary, clean_mask) 
    # ========================================================
    
    save_path = 'my_map_fixed3.pgm'
    cv2.imwrite(save_path, binary)
    print(f"✅ 完美的黑白地图已保存至: {save_path} (边缘已内缩 {erosion_pixels} 像素)")

    # 5. 多边形拟合 (仅用于验证提取逻辑，不再画在输出图上)
    epsilon = epsilon_ratio * cv2.arcLength(outer_contour, True)
    approx = cv2.approxPolyDP(outer_contour, epsilon, True)
    
    # ================= 可视化部分 =================
    plt.figure(figsize=(14, 6))

    # 左图：原始地图
    plt.subplot(1, 2, 1)
    plt.title("2. Pure Black & White Mask")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    # 右图：处理后的纯黑白二值化图
    plt.subplot(1, 2, 2)
    plt.title(f"3. Mask (Kernel:{kernel_size}, Edge Shrunk:{erosion_pixels})")
    
    # 直接使用灰度模式显示 binary 图像
    plt.imshow(binary, cmap='gray')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    # 💡 注意：现在 erosion_pixels 只会影响外墙边缘！你可以大胆把它调大！
    # 比如设为 4 或 5，相当于让车子离墙壁远 20~25 厘米，但过中间箱子时依然原样穿过！
    preview_f2c_polygon(
        pgm_path='my_map_fixed.pgm',  # 请确保这里是你电脑上原始的图片名字
        kernel_size=6,       
        erosion_pixels=10,    # <--- 大胆调这个数值，只会缩边缘！
        epsilon_ratio=0.020  
    )