from ultralytics import YOLO
import cv2

# 加载最小的 YOLOv8 模型，第一次运行会自动下载权重文件（约 6MB）
model = YOLO("yolov8n.pt")

# 对官方示例图做检测（一张有公交车和行人的街景）
results = model("https://ultralytics.com/images/bus.jpg")

# 把检测到的每个物体打印出来：类别、置信度、框的位置
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    print(f"检测到: {model.names[cls_id]}, 置信度: {conf:.2f}")

# 把画好框的图存下来
annotated = results[0].plot()
cv2.imwrite("day5_result.jpg", annotated)
print("结果图已保存为 day5_result.jpg")