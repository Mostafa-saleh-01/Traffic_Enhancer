import cv2
import time
import serial
import requests
import threading
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
from collections import deque

# CONFIGURATION / TUNABLE PARAMETERS

YOLO_MODEL = "yolov8n.pt"
IMG_SIZE = 640
CONF_THRESH = 0.25
IOU_THRESH = 0.45
MIN_BOX_AREA = 400
MOTION_OVERLAP_THRESH = 0.15
SMOOTH_WINDOW = 5
CAM_INDEX = 1

# Telegram Setup

BOT_TOKEN = "8249774665:AAF-tCqD81DY_A-nob-g8Vvf1qq0MkL0les"
CHAT_ID = [6192385092, 742000924]  # users to receive alerts

# Only these chat IDs can trigger Emergency
ADMINS = [6192385092]  # admin IDs

# Normal congestion alert
CONGESTION_MESSAGE = (
    "🚨 *Traffic Alert*\n\n"
    "There is congestion now in **El Nabawy Elmohandes street** (Kafr El-Sheikh).\n\n"
    "Suggested alternative road:\n"
    "➡ **al-khalifa al-maamoun street**\n"
    "📍 Location:\n"
    "https://maps.app.goo.gl/Bif7rGTuHb7sWqa9A"
)

# Emergency alert for emergency vehicles
EMERGENCY_MESSAGE = (
    "🚨 *Emergency Vehicle Alert*\n\n"
    "An emergency vehicle is passing through **El Nabawy Elmohandes street** (Kafr El-Sheikh).\n"
    "Please avoid the emergency lane and give way immediately.\n\n"
    "Suggested alternative road:\n"
    "➡ **al-khalifa al-maamoun street**\n"
    "📍 Location:\n"
    "https://maps.app.goo.gl/Bif7rGTuHb7sWqa9A"
)

def send_telegram(text, chat_list=CHAT_ID):
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        for chat in chat_list:
            requests.get(
                url,
                params={"chat_id": chat, "text": text, "parse_mode": "Markdown"},
                timeout=1
            )
    except Exception as e:
        print("⚠ Telegram message failed:", e)

congestion_alert_sent = False

# Telegram Emergency Listener

last_update_id = 0

def telegram_listener():
    global last_update_id
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates"

    while True:
        try:
            response = requests.get(
                url,
                params={"offset": last_update_id + 1, "timeout": 10},
                timeout=15
            ).json()

            if response.get("ok"):
                for update in response["result"]:
                    last_update_id = update["update_id"]

                    message = update.get("message", {})
                    text = message.get("text", "").strip()
                    chat_id = message.get("chat", {}).get("id")

                    # Only allow admins to trigger Emergency
                    if text.lower() == "emergency" and chat_id in ADMINS:
                        # Send EMERGENCY message to all users
                        send_telegram(EMERGENCY_MESSAGE, chat_list=CHAT_ID)
                        # Force TL1 & TL3 green, TL2 & TL4 red
                        send_to_arduino("TL13_GREEN")
                        print("⚠ Emergency vehicle alert activated by admin!")

        except Exception as e:
            print("⚠ Telegram listener error:", e)

        time.sleep(1)

# Start Telegram listener thread
threading.Thread(target=telegram_listener, daemon=True).start()

# Arduino Setup

arduino_port = "COM8"
try:
    arduino = serial.Serial(arduino_port, 115200, timeout=1)
    time.sleep(2)
    print("Arduino connected.")
except:
    arduino = None
    print("⚠ Arduino NOT connected.")

def send_to_arduino(msg):
    if arduino:
        arduino.write((msg + "\n").encode())
        print(f"[Arduino] {msg}")

# Traffic light timing

TL_CYCLE = 10
last_switch = time.time()
TL_state = 0

# YOLO + DeepSORT initialization

print("Loading YOLO model:", YOLO_MODEL)
model = YOLO(YOLO_MODEL)
tracker = DeepSort(max_age=30, n_init=3)

# Video Input

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print("❌ Cannot open camera index", CAM_INDEX)
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output_analysis.mp4", fourcc, fps, (width, height))

BACKEND_URL = "http://127.0.0.1:8000/update"
start_time = time.time()

bg_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
history = deque(maxlen=SMOOTH_WINDOW)

def motion_overlap_fraction(mask, x1, y1, x2, y2):
    h, w = mask.shape
    x1c = max(0, min(w-1, x1))
    x2c = max(0, min(w-1, x2))
    y1c = max(0, min(h-1, y1))
    y2c = max(0, min(h-1, y2))
    if x2c <= x1c or y2c <= y1c:
        return 0.0
    roi = mask[y1c:y2c, x1c:x2c]
    if roi.size == 0:
        return 0.0
    motion_pixels = int((roi > 0).sum())
    area = roi.shape[0] * roi.shape[1]
    return motion_pixels / float(area) if area > 0 else 0.0

print("Starting main loop... (press 'q' to quit)")

# MAIN LOOP

while True:
    ret, frame = cap.read()
    if not ret:
        time.sleep(0.1)
        continue

    elapsed = int(time.time() - start_time)
    timer_text = f"{elapsed//3600:02d}:{(elapsed%3600)//60:02d}:{elapsed%60:02d}"
    cv2.putText(frame, f"Timer: {timer_text}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 3)

    fgmask = bg_sub.apply(frame)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_DILATE, kernel, iterations=1)

    results = model(frame, imgsz=IMG_SIZE, conf=CONF_THRESH,
                    iou=IOU_THRESH, verbose=False)

    detections = []
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            area = (x2 - x1) * (y2 - y1)
            if area < MIN_BOX_AREA:
                continue
            overlap = motion_overlap_fraction(fgmask, x1, y1, x2, y2)
            if overlap < MOTION_OVERLAP_THRESH:
                continue
            w, h = float(x2 - x1), float(y2 - y1)
            detections.append(([float(x1), float(y1), w, h], conf, "object"))

    tracks = tracker.update_tracks(detections, frame=frame)
    car_count = sum(1 for t in tracks if t.is_confirmed())
    history.append(car_count)
    smooth_count = int(np.median(history)) if history else car_count

    for track in tracks:
        if not track.is_confirmed():
            continue
        x1, y1, x2, y2 = map(int, track.to_ltrb())
        cx, cy = int((x1+x2)/2), int((y1+y2)/2)
        cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)
        cv2.putText(frame, f"ID {track.track_id}", (cx-15, cy-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255),1)

    cv2.putText(frame, f"Cars in View: {smooth_count}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,0),3)

    if time.time() - last_switch >= TL_CYCLE:
        TL_state = 1 - TL_state
        last_switch = time.time()
        if TL_state == 0:
            send_to_arduino("TL13_GREEN")
        else:
            send_to_arduino("TL24_GREEN")

    congestion = smooth_count >= 5
    try:
        requests.post(BACKEND_URL,
                      json={"car_count": smooth_count, "congestion": congestion},
                      timeout=0.3)
    except:
        pass

    # Send normal congestion message
    if congestion and not congestion_alert_sent:
        send_telegram(CONGESTION_MESSAGE)
        congestion_alert_sent = True
    elif not congestion:
        congestion_alert_sent = False

    out.write(frame)
    cv2.imshow("AI Object Detector (4 TL)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
send_to_arduino("OFF")
cap.release()
out.release()
cv2.destroyAllWindows()
if arduino:
    arduino.close()
print("Done.")
