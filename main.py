# ============================
# AI CCTV Surveillance - Part 1
# ============================

from ultralytics import YOLO
import cv2
import os
import time
import requests
from datetime import datetime

# -----------------------------
# Load YOLO Model
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# Telegram Settings
# -----------------------------
BOT_TOKEN = "YOUR_BOT_TOKEN"
CHAT_ID = "YOUR_CHAT_ID"

# -----------------------------
# Create Folders
# -----------------------------
os.makedirs("screenshots", exist_ok=True)
os.makedirs("recordings", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# -----------------------------
# Telegram Function
# -----------------------------
def send_telegram(image_path):
    try:
        # Send Alert Message
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            data={
                "chat_id": CHAT_ID,
                "text": "🚨 AI CCTV ALERT!\nPerson Detected!"
            }
        )

        # Send Photo
        with open(image_path, "rb") as photo:
            requests.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                data={"chat_id": CHAT_ID},
                files={"photo": photo}
            )

        print("✅ Telegram Alert Sent")

    except Exception as e:
        print("❌ Telegram Error:", e)

# -----------------------------
# Camera
# -----------------------------
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("❌ Camera open aagala!")
    exit()

# -----------------------------
# Video Recording
# -----------------------------
frame_width = int(camera.get(3))
frame_height = int(camera.get(4))

video_name = f"recordings/{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"

fourcc = cv2.VideoWriter_fourcc(*"XVID")

out = cv2.VideoWriter(
    video_name,
    fourcc,
    20.0,
    (frame_width, frame_height)
)

print("✅ Camera Started...")
print("Press Q to Exit")
# -----------------------------
# Detection Loop
# -----------------------------
last_alert_time = 0
ALERT_COOLDOWN = 10  # seconds

while True:

    ret, frame = camera.read()

    if not ret:
        print("❌ Frame read failed!")
        break

    # Run YOLO
    results = model(frame)

    # Save video
    out.write(frame)

    for result in results:

        for box in result.boxes:

            cls = int(box.cls[0])

            # Person class = 0
            if cls == 0:

                confidence = float(box.conf[0])

                # Ignore low confidence detections
                if confidence < 0.50:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Draw Rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                label = f"Person {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                current_time = time.time()

                # Send alert only once every 10 seconds
                if current_time - last_alert_time > ALERT_COOLDOWN:

                    image_name = f"screenshots/person_{int(current_time)}.jpg"

                    cv2.imwrite(image_name, frame)

                    send_telegram(image_name)

                    last_alert_time = current_time

    cv2.imshow("AI CCTV Surveillance", frame)
    # -----------------------------
# Exit Program
# -----------------------------
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------
# Cleanup
# -----------------------------
camera.release()
out.release()
cv2.destroyAllWindows()

print("✅ AI CCTV Closed")