import cv2
import time
import pyautogui
from ultralytics import YOLO

window_name = "Detected Image"

model = YOLO("./models/best.pt")

results = model("./target.png", conf=0.1)
detections = results[0].boxes

image = cv2.imread("./target.png")

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 640, 640)
cv2.moveWindow(window_name, 100, 100)

cv2.imshow(window_name, image)

x, y, width, height = cv2.getWindowImageRect(window_name)

print(x, y, width, height)

for detection in detections:
    x1, y1, x2, y2 = detection.xyxy[0]
    width = int(x2 - x1)
    height = int(y2 - y1)

    for i in range(1, 101):
        current_x1 = int(x1 + (width * (i / 100)))
        current_y1 = int(y1 + (height * (i / 100)))
        current_x2 = int(x2 - (width * (1 - i / 100)))
        current_y2 = int(y2 - (height * (1 - i / 100)))

        temp_image = image.copy()

        # pyautogui.moveTo(x + current_x1, y + current_y1)

        cv2.rectangle(temp_image, (int(x1), int(y1)), (current_x1, current_y1), (0, 255, 0), 2)

        cv2.imshow(window_name, temp_image)

    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), 2)

cv2.waitKey(0)
cv2.destroyAllWindows()
