import cv2
import time

# 外接攝影機可能是 0、1 或 2
CAMERA_ID = 0

# Windows 使用 DirectShow
cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    raise RuntimeError("無法開啟攝影機")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Camera opened")
print("Width:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print("Height:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Requested FPS:", cap.get(cv2.CAP_PROP_FPS))

prev_time = time.perf_counter()
fps = 0.0

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("無法讀取影像")
            break

        now = time.perf_counter()

        instant_fps = 1 / max(now - prev_time, 0.000001)
        fps = 0.9 * fps + 0.1 * instant_fps
        prev_time = now

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Webcam Test", frame)

        # 按 Q 關閉
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()