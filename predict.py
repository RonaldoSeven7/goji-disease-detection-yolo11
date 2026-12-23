import os
from ultralytics import YOLO
import glob

def predict():
    # 1. 模型路径
    # ⚠️ 注意：如果你之前的训练生成了 exp_result4，这里要改成 exp_result4
    weights_path = 'Goji_Project/exp_result/weights/best.pt'

    if not os.path.exists(weights_path):
        print(f"❌ 找不到权重文件: {weights_path}")
        print("请检查路径是否正确 (比如是不是在 exp_result4 里?)")
        return

    print(f"Loading model from: {weights_path}")
    model = YOLO(weights_path)

    # 2. 自动找一张图片测试
    test_images = glob.glob('datasets/test/images/*.jpg')
    if not test_images:
        test_images = glob.glob('datasets/valid/images/*.jpg')

    if not test_images:
        print("❌ 找不到测试图片，请检查 datasets 文件夹。")
        return

    target_image = test_images[0]
    print(f"🔍 正在检测图片: {target_image}")

    # 3. 进行推理
    results = model.predict(
        source=target_image,
        save=True,
        # --- 修改重点 ---
        device=0,  # 强制使用 GPU 进行推理
        # ----------------
        project='Goji_Project',
        name='predict_result'
    )

    print(f"✅ 检测完成！请去 Goji_Project/predict_result 文件夹里查看结果图。")

if __name__ == '__main__':
    predict()