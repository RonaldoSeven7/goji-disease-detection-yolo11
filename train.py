from ultralytics import YOLO
import torch # 导入torch以检查显卡

def train_model():
    # 0. 检查显卡是否可用 (这一步是给你看着放心的)
    if torch.cuda.is_available():
        print(f"🎉 恭喜！发现了显卡: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ 警告：依然没有检测到显卡，将使用 CPU 训练。请检查 PyTorch 版本。")

    # 1. 加载模型
    model = YOLO('yolo11n.pt')

    print("🚀 开始训练宁夏枸杞(及红枣等)检测模型...")

    # 2. 开始训练
    results = model.train(
        data='datasets/data.yaml',
        epochs=10,
        imgsz=640,
        # --- 修改重点 ---
        device=0,      # 强制使用 GPU (0表示第一张显卡)
        batch=16,      # 使用GPU时，通常可以设大一点，比如 16 或 32 (取决于显存)
        workers=2,     # Windows下 GPU 训练可以尝试设为 2 或 4，如果报错改为 0
        # ----------------
        project='Goji_Project',
        name='exp_result'
    )

    print("✅ 训练完成！结果已保存在 Goji_Project/exp_result 文件夹中。")

if __name__ == '__main__':
    train_model()