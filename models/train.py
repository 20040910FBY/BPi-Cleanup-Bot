# train.py
from ultralytics import YOLO
import os

if __name__ == '__main__':
    # 切换到数据集目录
    os.chdir(r'C:\Users\26401\PythonProject\bottle_3.v1i.yolov11')

    print("=" * 50)
    print("开始训练 YOLO11n 模型")
    print("=" * 50)

    # 检查数据集
    for folder in ['train', 'valid', 'test']:
        img_path = f'{folder}/images'
        if os.path.exists(img_path):
            count = len(os.listdir(img_path))
            print(f"{folder}: {count} 张图片")

    # 加载模型
    model = YOLO('yolo11n.pt')

    # 训练
    results = model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,  # 使用 GPU，如果没有则改成 'cpu'
        workers=0,  # 关键修改：将 workers 改为 0，避免多进程问题
        patience=30,
        save=True,
        plots=True,
        project='runs/train',
        name='bottle_detector'
    )

    print("\n✅ 训练完成！")
    print("模型保存在: runs/train/bottle_detector/weights/best.pt")