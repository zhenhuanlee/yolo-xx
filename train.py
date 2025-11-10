from ultralytics import YOLO
import cv2

model = YOLO("yolo11l.pt")  # 也可以使用 "yolo11s.pt" 等更大模型

# 2. 在您的数据集上训练模型
train_results = model.train(
    data="dataset.yaml",  # 替换为您的数据集配置文件路径
    epochs=1,                 # 初始训练周期数（可调整）
    imgsz=[600, 1067],                 # 训练图像尺寸
    device="cpu",              # 使用 "0" 或 "cuda" 如果有GPU
    batch=1,                   # 批次大小（根据GPU内存调整）
    verbose=True,
)

# Evaluate the model's performance on the validation set
metrics = model.val()

# Perform object detection on an image
results = model("./target.png", conf=0.1)  # Predict on an image
results[0].show()  # Display results

# Export the model to ONNX format for deployment
# path = model.export(format="onnx")  # Returns the path to the exported model
