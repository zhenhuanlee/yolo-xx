import cv2
import pyautogui
from ultralytics import YOLO

# 加载模型
model = YOLO("./models/best.pt")

while True:
    # 捕获游戏画面（假设使用 OpenCV 捕获屏幕）
    screen = cv2.imread("target.png")  # 替换为实际的屏幕捕获代码

    # 执行目标检测
    results = model(screen, conf=0.5)

    # 获取检测结果
    detections = results[0].boxes

    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy[0]
        # 计算目标中心点
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # 模拟鼠标点击目标
        pyautogui.click(center_x, center_y)

    # 添加退出条件
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
