import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from dispatch import dispatch_event
from incident_manager import IncidentManager
from risk_monitor import RiskMonitor

BASE_DIR = Path(__file__).resolve().parent

ACCIDENT_MODEL = BASE_DIR / "best_v4_1.pt"     
VEHICLE_MODEL = "yolov8n.pt"               
VIDEO_PATH = BASE_DIR / "input_video1.mp4"

OUTPUT_DIR = BASE_DIR / "accident_evidence"
CSV_PATH = BASE_DIR / "incident_log.csv"
OUTPUT_VIDEO = BASE_DIR / "processed_video.mp4"

CAMERA_ID = "Camera-01"
LOCATION = "Main Road"
LATITUDE = 11.9416    
LONGITUDE = 79.8083

# --- accident confirmation ---
CONFIDENCE_THRESHOLD = 0.50   
DISPLAY_CONFIDENCE = 0.25    
WINDOW = 15                   
MIN_HITS = 8               
END_GAP = 90             

# --- risk alerts (get METERS_PER_PIXEL from calibrate.py) ---
ENABLE_RISK_ALERTS = True
METERS_PER_PIXEL = 0.01749  
SPEED_LIMIT_KMH = 60
MONITOR_ZONE = None        
ENABLE_NEAR_MISS = True

AUTO_DIRECTION = True
ROAD_DIR = None
LANES = []           
SHOW_LANES = True    

# --- near-miss sensitivity (experimental) ---
NEAR_MISS_DISTANCE_PX = 100   
NEAR_MISS_TTC_SECONDS = 0.8   

SCENE_CUT_THRESHOLD = 40

# --- which part of the video to process ---
START_SECOND = 0
END_SECOND = 8

# --- other switches ---
ENABLE_EXPLANATIONS = True    
SHOW_VIDEO = True             
SAVE_VIDEO = True
CLEAR_OLD_RESULTS = True     

# 2. CHECK FILES AND CLEAN OLD RESULTS

if not ACCIDENT_MODEL.is_file():
    raise FileNotFoundError(f"Model not found: {ACCIDENT_MODEL}. Put best.pt in this folder.")
if not VIDEO_PATH.is_file():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}. Name your video input_video.mp4.")

if CLEAR_OLD_RESULTS:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    for old_file in (CSV_PATH, BASE_DIR / "dispatch_log.csv"):
        if old_file.exists():
            old_file.unlink()

# 3. LOAD MODELS

accident_model = YOLO(str(ACCIDENT_MODEL))
vehicle_model = YOLO(VEHICLE_MODEL)
print("Accident classes:", accident_model.names)

explainer = None
if ENABLE_EXPLANATIONS:
    try:
        from explain import Explainer
        explainer = Explainer(ACCIDENT_MODEL)
        print("Explanations (EigenCAM) ready.")
    except Exception as error:
        print("Explanations disabled:", error)
        
# 4. OPEN VIDEO

cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Video: {width}x{height}, {fps:.1f} FPS, {total_frames} frames")

start_frame = int(START_SECOND * fps)
if start_frame > 0:
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
end_frame = int(END_SECOND * fps) if END_SECOND is not None else None

writer = None
if SAVE_VIDEO:
    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

manager = IncidentManager(
    output_dir=OUTPUT_DIR,
    csv_path=CSV_PATH,
    fps=fps,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    window=WINDOW,
    min_hits=MIN_HITS,
    end_gap=END_GAP,
    camera_id=CAMERA_ID,
    latitude=LATITUDE,
    longitude=LONGITUDE,
    location=LOCATION,
)

risk_monitor = RiskMonitor(
    fps=fps,
    meters_per_pixel=METERS_PER_PIXEL,
    road_dir=ROAD_DIR,
    lanes=LANES,
    speed_limit_kmh=SPEED_LIMIT_KMH,
    zone=MONITOR_ZONE,
    enable_near_miss=ENABLE_NEAR_MISS,
    near_miss_px=NEAR_MISS_DISTANCE_PX,
    near_miss_ttc_s=NEAR_MISS_TTC_SECONDS,
    auto_direction=AUTO_DIRECTION,
)

# 5. PROCESS FRAMES

banner_text = ""
banner_until = 0
frame_number = start_frame
previous_small = None
last_cut_frame = -1000


def show_banner(text, until_frame):
    global banner_text, banner_until
    banner_text, banner_until = text, until_frame


try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_number += 1
        if end_frame is not None and frame_number > end_frame:
            break

        # ---- scene cut check (video made of several clips) ----
        scene_cut = False
        if SCENE_CUT_THRESHOLD is not None:
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36))
            if previous_small is not None:
                difference = float(np.mean(cv2.absdiff(small, previous_small)))
                if difference > SCENE_CUT_THRESHOLD and frame_number - last_cut_frame > 15:
                    scene_cut = True
                    last_cut_frame = frame_number
                    print(f"Scene cut at frame {frame_number} (difference {difference:.0f}): tracking reset.")
                    risk_monitor.reset()
                    manager.on_scene_change()
            previous_small = small

        # ---- step 1: accident model ----
        result = accident_model.predict(
            source=frame, imgsz=640, conf=DISPLAY_CONFIDENCE, verbose=False
        )[0]

        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            detections.append({
                "class_name": accident_model.names[class_id],
                "confidence": float(box.conf[0].item()),
                "box": tuple(int(v) for v in box.xyxy[0].tolist()),
            })

        annotated = result.plot()  

        if SHOW_LANES:
            for polygon, _direction in LANES:
                cv2.polylines(annotated, [np.array(polygon, dtype=np.int32)], True, (255, 200, 0), 1)

        # ---- step 2: vehicle tracking ----
        tracks = []
        if ENABLE_RISK_ALERTS:
            tracked = vehicle_model.track(
                frame, persist=not scene_cut, tracker="bytetrack.yaml",
                classes=[2, 3, 5, 7],     
                conf=0.30, verbose=False,
            )[0]

            if tracked.boxes is not None and tracked.boxes.id is not None:
                ids = tracked.boxes.id.int().tolist()
                boxes = tracked.boxes.xyxy.tolist()
                for track_id, (x1, y1, x2, y2) in zip(ids, boxes):
                    tracks.append((track_id, (x1 + x2) / 2, (y1 + y2) / 2))
                    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 1)
                    cv2.putText(annotated, f"id{track_id}", (int(x1), int(y1) - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

        # ---- step 3: risk alerts ----
        if ENABLE_RISK_ALERTS:
            for risk in risk_monitor.update(frame_number, tracks):
                cx, cy = risk["box_center"]
                cv2.circle(annotated, (cx, cy), 25, (0, 165, 255), 3)
                event = manager.log_risk(annotated, risk, frame_number)
                dispatch_event(event, OUTPUT_DIR / event["Evidence File"])
                show_banner(f"RISK: {risk['type']}", frame_number + int(fps * 3))

        # ---- step 4: accident confirmation ----
        event = manager.update(annotated, detections, frame_number)
        if event is not None:
            dispatch_event(event, OUTPUT_DIR / event["Evidence File"])
            show_banner(f"{event['Event Kind']}: {event['Type']}", frame_number + int(fps * 4))

            if explainer is not None and event["Event Kind"] == "ACCIDENT":
                try:
                    explainer.save_heatmap(frame, OUTPUT_DIR / f"{event['Event ID']}_xai.jpg")
                    print("Heatmap saved for", event["Event ID"])
                except Exception as error:
                    print("Heatmap failed (not critical):", error)

        # ---- banner on screen ----
        if frame_number <= banner_until and banner_text:
            cv2.rectangle(annotated, (0, 0), (width, 40), (0, 0, 200), -1)
            cv2.putText(annotated, banner_text, (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        if writer is not None:
            writer.write(annotated)

        if SHOW_VIDEO:
            cv2.imshow("TAERM - press q to stop", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Stopped by user.")
                break

        if frame_number % 100 == 0:
            print(f"Processed {frame_number}/{total_frames} frames")

finally:
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

# 6. SUMMARY

print("\n" + "=" * 55)
print("PROCESSING COMPLETE")
print("=" * 55)
print("Frames processed :", frame_number)
print("Accidents logged :", manager.accident_count)
print("Risk alerts      :", manager.risk_count)
print("Incident log     :", CSV_PATH)
print("Evidence folder  :", OUTPUT_DIR)
if SAVE_VIDEO:
    print("Processed video  :", OUTPUT_VIDEO)
print("=" * 55)
