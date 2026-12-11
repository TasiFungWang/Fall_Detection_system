import cv2
import torch
import time
from ultralytics import YOLO

# =====================================
# 1. 基本設定
# =====================================

CAMERA_ID = 1
WIDTH = 1280
HEIGHT = 720
CAMERA_FPS = 30
IMAGE_SIZE = 640

# =====================================
# 2. 載入 YOLO 模型
# =====================================

print("Loading YOLO11n-Pose...")

model = YOLO("yolo11n-pose.pt")

use_cuda = torch.cuda.is_available()
device = 0 if use_cuda else "cpu"

print("CUDA Available:", use_cuda)

if use_cuda:
    print("GPU:", torch.cuda.get_device_name(0))

# =====================================
# 3. 初始化攝影機
# =====================================

cap = cv2.VideoCapture(
    CAMERA_ID,
    cv2.CAP_MSMF
)

if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

print("Camera opened")
print("Backend:", cap.getBackendName())
print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Reported FPS:", cap.get(cv2.CAP_PROP_FPS))

# =====================================
# 4. 即時人體骨架辨識
# =====================================

prev_time = time.perf_counter()
fps = 0.0

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("無法讀取攝影機影像")
            break

        # YOLO + ByteTrack
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=device,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        result = results[0]

        # 繪製骨架與 Bounding Box
        annotated = result.plot()

        # 計算整體 FPS
        now = time.perf_counter()

        instant_fps = 1 / max(
            now - prev_time, 0.000001
        )

        fps = 0.9 * fps + 0.1 * instant_fps
        prev_time = now

        # YOLO 模型推論時間（ms）
        inference_ms = result.speed.get(
            "inference", 0
        )

        # 計算偵測到的人體數量
        person_count = (
            len(result.boxes)
            if result.boxes is not None
            else 0
        )

        # 顯示效能資訊
        information = [
            f"FPS: {fps:.1f}",
            f"Inference: {inference_ms:.1f} ms",
            f"Persons: {person_count}",
            f"Device: {'CUDA' if use_cuda else 'CPU'}"
        ]

        for i, text in enumerate(information):

            cv2.putText(
                annotated,
                text,
                (20, 35 + i * 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow("YOLO Pose Test", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("程式已停止")

finally:
    cap.release()
    cv2.destroyAllWindows()