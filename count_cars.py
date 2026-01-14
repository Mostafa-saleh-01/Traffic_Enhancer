import cv2
import time
import serial
import requests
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
CHAT_ID = [6192385092, 5494708181]

def send_telegram(text):
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        for chat in CHAT_ID:
            requests.get(url, params={"chat_id": chat, "text": text}, timeout=1)
    except Exception as e:
        print("⚠ Telegram message failed:", e)

congestion_alert_sent = False


# Arduino Setup

arduino_port = "COM8"
try:
    arduino = serial.Serial(arduino_port, 115200, timeout=1)
    time.sleep(2)
    print("Arduino connected.")
except:
    arduino = None
    print("Arduino NOT connected.")

def send_to_arduino(msg):
    if arduino:
        arduino.write((msg + "\n").encode())
        print(f"[Arduino] {msg}")


# Traffic light timing

TL_CYCLE = 10  # seconds
last_switch = time.time()
TL_state = 0  # 0 = TL1&3 green, TL2&4 red | 1 = TL1&3 red, TL2&4 green


# YOLO + DeepSORT initialization

print("Loading YOLO model:", YOLO_MODEL)
model = YOLO(YOLO_MODEL)
tracker = DeepSort(max_age=30, n_init=3)

# -----------------------------------------
# Video Input
# -----------------------------------------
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

# -----------------------------------------
# MAIN LOOP
# -----------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("frame read failed, retrying...")
        time.sleep(0.1)
        continue

    elapsed = int(time.time() - start_time)
    timer_text = f"{elapsed//3600:02d}:{(elapsed%3600)//60:02d}:{elapsed%60:02d}"
    cv2.putText(frame, f"Timer: {timer_text}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 3)

    # motion mask
    fgmask = bg_sub.apply(frame)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_DILATE, kernel, iterations=1)

    # YOLO detection
    results = model(frame, imgsz=IMG_SIZE, conf=CONF_THRESH, iou=IOU_THRESH, device=None, augment=False, verbose=False)
    detections = []
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            area = (x2 - x1) * (y2 - y1)
            if area < MIN_BOX_AREA: continue
            overlap = motion_overlap_fraction(fgmask, x1, y1, x2, y2)
            if overlap < MOTION_OVERLAP_THRESH: continue
            w, h = float(x2 - x1), float(y2 - y1)
            detections.append(([float(x1), float(y1), w, h], conf, "object"))

    # Tracking
    tracks = tracker.update_tracks(detections, frame=frame)
    car_count = sum(1 for t in tracks if t.is_confirmed())
    history.append(car_count)
    smooth_count = int(np.median(np.array(history))) if len(history) > 0 else car_count

    for track in tracks:
        if not track.is_confirmed(): continue
        x1, y1, x2, y2 = map(int, track.to_ltrb())
        cx, cy = int((x1+x2)/2), int((y1+y2)/2)
        cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)
        cv2.putText(frame, f"ID {track.track_id}", (cx-15, cy-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255),1)

    cv2.putText(frame, f"Cars in View: {smooth_count}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,0),3)

    # -------------------------
    # Traffic light alternation
    # -------------------------
    if time.time() - last_switch >= TL_CYCLE:
        TL_state = 1 - TL_state  # toggle state
        last_switch = time.time()
        if TL_state == 0:
            send_to_arduino("TL13_GREEN")  # TL1&3 green, TL2&4 red
        else:
            send_to_arduino("TL24_GREEN")  # TL2&4 green, TL1&3 red

    # backend update
    congestion = smooth_count >= 5
    try:
        requests.post(BACKEND_URL, json={"car_count": int(smooth_count), "congestion": congestion}, timeout=0.3)
    except Exception:
        pass

    # telegram alert
    if congestion and not congestion_alert_sent:
        message = (
            "🚨 *Traffic Alert*\n\n"
            "There is congestion now in **شارع النبوي المهندس** (Kafr El-Sheikh).\n\n"
            "Suggested alternative road:\n"
            "➡ **شارع الخليفة المأمون**\n"
            "📍 Location:\n"
            "https://maps.app.goo.gl/Bif7rGTuHb7sWqa9A"
        )
        send_telegram(message)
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
