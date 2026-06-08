import cv2
import numpy as np
import matplotlib.pyplot as plt

def generate_pipeline(pgm_path):
    # ========================================================
    # 🌟 流程 1 (第一段代码)：从图1导出图2
    # 参数：kernel_size=7, erosion_pixels=1
    # ========================================================
    kernel_size1 = 7
    erosion_pixels1 = 1
    
    # 1. 读取原始地图 (图1)
    img1 = cv2.imread(pgm_path, cv2.IMREAD_GRAYSCALE)
    if img1 is None:
        print(f"❌ 找不到文件: {pgm_path}")
        return

    # 2. 二值化
    _, binary1 = cv2.threshold(img1, 250, 255, cv2.THRESH_BINARY)

    # 3. 形态学滤波
    kernel_open1 = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size1, kernel_size1))
    binary1 = cv2.morphologyEx(binary1, cv2.MORPH_OPEN, kernel_open1)

    kernel_close1 = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size1, kernel_size1))
    binary1 = cv2.morphologyEx(binary1, cv2.MORPH_CLOSE, kernel_close1)

    # 4. 安全半径腐蚀 (全局)
    if erosion_pixels1 > 0:
        kernel_erode1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                                 (2 * erosion_pixels1 + 1, 2 * erosion_pixels1 + 1))
        binary1 = cv2.erode(binary1, kernel_erode1)

    # 5. 寻找轮廓并用掩膜抹除外部
    contours1, _ = cv2.findContours(binary1, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours1:
        print("❌ 流程 1 提取失败！")
        return
    max_idx1 = np.argmax([cv2.contourArea(c) for c in contours1])
    outer_contour1 = contours1[max_idx1]

    clean_mask1 = np.zeros_like(binary1)
    cv2.drawContours(clean_mask1, [outer_contour1], -1, 255, cv2.FILLED)
    img2 = cv2.bitwise_and(binary1, clean_mask1)

    # 保存图2
    save_path_img2 = 'my_map_fixed.pgm'
    cv2.imwrite(save_path_img2, img2)
    print(f"✅ 流程1完成：图2 已保存至 {save_path_img2}")


    # ========================================================
    # 🌟 流程 2 (第二段代码)：从图2导出图3
    # 这里的输入直接使用上面的 img2
    # 参数：kernel_size=6, erosion_pixels=10
    # ========================================================
    kernel_size2 = 6
    erosion_pixels2 = 10
    
    # 1. 重新二值化 (针对刚才导出的 img2)
    _, binary2 = cv2.threshold(img2, 250, 255, cv2.THRESH_BINARY)

    # 2. 形态学滤波
    kernel_open2 = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size2, kernel_size2))
    binary2 = cv2.morphologyEx(binary2, cv2.MORPH_OPEN, kernel_open2)

    kernel_close2 = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size2, kernel_size2))
    binary2 = cv2.morphologyEx(binary2, cv2.MORPH_CLOSE, kernel_close2)

    # 3. 寻找轮廓
    contours2, _ = cv2.findContours(binary2, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours2:
        print("❌ 流程 2 提取失败！")
        return
    max_idx2 = np.argmax([cv2.contourArea(c) for c in contours2])
    outer_contour2 = contours2[max_idx2]

    # 4. 核心神技：制作实心掩膜，仅仅腐蚀掩膜外边界
    clean_mask2 = np.zeros_like(binary2)
    cv2.drawContours(clean_mask2, [outer_contour2], -1, 255, cv2.FILLED)

    if erosion_pixels2 > 0:
        kernel_erode2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                                 (2 * erosion_pixels2 + 1, 2 * erosion_pixels2 + 1))
        clean_mask2 = cv2.erode(clean_mask2, kernel_erode2)

    # 5. 原始二值图和缩小后的掩膜做运算
    img3 = cv2.bitwise_and(binary2, clean_mask2)

    # 保存图3
    save_path_img3 = 'my_map_fixed3.pgm'
    cv2.imwrite(save_path_img3, img3)
    print(f"✅ 流程2完成：图3 已保存至 {save_path_img3}")


    # ========================================================
    # 🌟 可视化部分：一图并排展示 图1、图2、图3
    # ========================================================
    plt.figure(figsize=(18, 6))

    # 左图：图1 (原始地图)
    plt.subplot(1, 3, 1)
    plt.title("1. Original Map")
    plt.imshow(img1, cmap='gray')
    plt.axis('off')

    # 中图：图2 (第一次处理输出)
    plt.subplot(1, 3, 2)
    plt.title(f"2. Phase 1 Mask\n(Kernel:{kernel_size1}, Global Erode:{erosion_pixels1})")
    plt.imshow(img2, cmap='gray')
    plt.axis('off')

    # 右图：图3 (第二次处理输出)
    plt.subplot(1, 3, 3)
    plt.title(f"3. Phase 2 Final Mask\n(Kernel:{kernel_size2}, Edge Shrunk:{erosion_pixels2})")
    plt.imshow(img3, cmap='gray')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    # 你只需要在这里填入最原始的图1的名字即可，程序会自动完成流水线！
    generate_pipeline(pgm_path='my_mapbak.pgm')