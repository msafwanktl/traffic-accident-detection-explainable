"""
incident_manager.py
-------------------
1. TEMPORAL VERIFICATION
   An accident is confirmed only when it is seen in at least `min_hits`
   of the last `window` frames (example: 5 of the last 10).
2. SEVERITY VOTING
   The severity is decided by a confidence-weighted vote over the window,
   and it can ESCALATE (trivial -> medium -> severe) while the incident is active.
3. LOGGING
   Every confirmed accident or risk alert is saved in incident_log.csv
   together with an evidence image.
"""

import csv
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2

from dispatch import PRIORITY, response_text

ACCIDENT_CLASSES = {"trivial_accident", "medium_accident", "severe_accident"}

SEVERITY_RANK = {"trivial_accident": 1, "medium_accident": 2, "severe_accident": 3}

SEVERITY_NAME = {
    "trivial_accident": "Minor",
    "medium_accident": "Moderate",
    "severe_accident": "Severe",
    "WRONG_WAY": "Risk",
    "OVERSPEED": "Risk",
    "NEAR_MISS": "Risk",
}

CSV_FIELDS = [
    "Event ID", "Event Kind", "Video Time", "Logged At", "Camera", "Location",
    "Latitude", "Longitude", "Type", "Severity", "Confidence", "Priority",
    "Recommended Response", "Evidence File",
]


def video_time(frame_number, fps):
    seconds = int(frame_number / fps)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class IncidentManager:
    def __init__(
        self,
        output_dir,
        csv_path,
        fps,
        confidence_threshold=0.50,
        window=10,
        min_hits=5,
        end_gap=90,
        camera_id="Camera-01",
        latitude=11.9416,
        longitude=79.8083,
        location="Main Road",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = Path(csv_path)

        self.fps = fps
        self.conf_threshold = confidence_threshold
        self.min_hits = min_hits
        self.end_gap = end_gap
        self.camera_id = camera_id
        self.latitude = latitude
        self.longitude = longitude
        self.location = location

        self.buffer = deque(maxlen=window)  # best accident detection per frame
        self.active = None                  # the incident that is currently open
        self.last_seen_frame = -10**9
        self.accident_count = 0
        self.risk_count = 0

        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    # ---------------- helper methods ----------------

    def _vote(self):
        """Confidence-weighted vote of the class inside the window."""
        score = Counter()
        confidences = {}
        for item in self.buffer:
            if item is not None:
                name = item["class_name"]
                score[name] += item["confidence"]
                confidences.setdefault(name, []).append(item["confidence"])
        winner = score.most_common(1)[0][0]
        mean_conf = sum(confidences[winner]) / len(confidences[winner])
        return winner, mean_conf

    def _save_image(self, image, event_id):
        name = f"{event_id}.jpg"
        cv2.imwrite(str(self.output_dir / name), image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return name

    def _write_row(self, row):
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)

    def _make_event(self, event_id, kind, event_type, confidence, frame_number, evidence):
        return {
            "Event ID": event_id,
            "Event Kind": kind,
            "Video Time": video_time(frame_number, self.fps),
            "Logged At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Camera": self.camera_id,
            "Location": self.location,
            "Latitude": self.latitude,
            "Longitude": self.longitude,
            "Type": event_type,
            "Severity": SEVERITY_NAME[event_type],
            "Confidence": round(confidence * 100, 1),
            "Priority": PRIORITY[event_type],
            "Recommended Response": response_text(event_type),
            "Evidence File": evidence,
        }

    # ---------------- accidents ----------------

    def update(self, image_with_boxes, detections, frame_number):
        """
        Call once per frame.
        detections: list of {"class_name", "confidence", "box"}
        Returns an event dictionary when a NEW accident is confirmed
        or when its severity ESCALATES. Otherwise returns None.
        """
        valid = [
            d for d in detections
            if d["class_name"] in ACCIDENT_CLASSES
            and d["confidence"] >= self.conf_threshold
        ]
        best = max(valid, key=lambda d: d["confidence"], default=None)
        self.buffer.append(best)

        if best is not None:
            self.last_seen_frame = frame_number

        hits = sum(item is not None for item in self.buffer)
        event = None

        if hits >= self.min_hits:
            class_name, confidence = self._vote()

            if self.active is None:
                self.accident_count += 1
                event_id = f"ACC-{self.accident_count:03d}"
                evidence = self._save_image(image_with_boxes, event_id)
                event = self._make_event(
                    event_id, "ACCIDENT", class_name, confidence, frame_number, evidence
                )
                self._write_row(event)
                self.active = {"id": event_id, "class": class_name}

            elif SEVERITY_RANK[class_name] > SEVERITY_RANK[self.active["class"]]:
                event_id = self.active["id"]
                evidence = self._save_image(image_with_boxes, f"{event_id}_escalated")
                event = self._make_event(
                    event_id, "ESCALATION", class_name, confidence, frame_number, evidence
                )
                self._write_row(event)
                self.active["class"] = class_name

        # close the incident after a long gap without any accident detection
        if self.active is not None and frame_number - self.last_seen_frame > self.end_gap:
            print(f"Incident {self.active['id']} ended.")
            self.active = None
            self.buffer.clear()

        return event

    def on_scene_change(self):
        """Call when the video jumps to a different camera view."""
        if self.active is not None:
            print(f"Incident {self.active['id']} closed (scene change).")
        self.active = None
        self.buffer.clear()

    # ---------------- risks ----------------

    def log_risk(self, image_with_boxes, risk, frame_number):
        """risk: dictionary from RiskMonitor.update(). Returns the event."""
        self.risk_count += 1
        event_id = f"RISK-{self.risk_count:03d}"
        evidence = self._save_image(image_with_boxes, event_id)
        event = self._make_event(
            event_id, "RISK", risk["type"], 0.90, frame_number, evidence
        )
        event["Confidence"] = "-"  # risks come from rules, not model confidence
        self._write_row(event)
        return event
