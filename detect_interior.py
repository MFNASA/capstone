from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import os

model = YOLO("yolov8n.pt")

folder_path = "dataset/foto/chair_dataset"  # sesuaikan di sini!
output_path = "output"

os.makedirs(output_path, exist_ok=True)

for file_name in os.listdir(folder_path):
    if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
        image_path = os.path.join(folder_path, file_name)
        results = model.predict(source=image_path, conf=0.4)

        for result in results:
            annotated = result.plot()
            save_path = os.path.join(output_path, file_name)
            cv2.imwrite(save_path, annotated)

print("✅ Semua gambar selesai diproses! Lihat hasil di folder 'output'")
