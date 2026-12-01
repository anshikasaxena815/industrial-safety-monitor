import os
import time
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from src.database import log_violation

class SafetyMonitorEngine:
    def __init__(self, model_path: str, conf_threshold: float = 0.45, cooldown_sec: int = 10):
        self.model = YOLO(model_path, task="detect")
        self.conf_threshold = conf_threshold
        self.cooldown_sec = cooldown_sec
        self.last_logged = {}
        os.makedirs("violations", exist_ok=True)

        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    def _get_danger_zone(self, frame_shape):
        h, w = frame_shape[:2]
        polygon = np.array([
            [int(w * 0.58), int(h * 0.52)],
            [int(w * 0.96), int(h * 0.52)],
            [int(w * 0.96), int(h * 0.95)],
            [int(w * 0.58), int(h * 0.95)]
        ], dtype=np.int32)
        zone = sv.PolygonZone(polygon=polygon, triggering_anchors=[sv.Position.BOTTOM_CENTER])
        zone_annotator = sv.PolygonZoneAnnotator(
            zone=zone,
            color=sv.Color.RED,
            thickness=2,
            text_thickness=1,
            text_scale=0.5
        )
        return zone, zone_annotator

    def _trigger_alert(self, frame, track_id: int, violation_type: str, severity: str):
        now = time.time()
        key = (track_id, violation_type)
        if now - self.last_logged.get(key, 0) >= self.cooldown_sec:
            self.last_logged[key] = now
            filename = f"violations/alert_{violation_type.lower()}_id{track_id}_{int(now)}.jpg"
            cv2.imwrite(filename, frame)
            log_violation(track_id, violation_type, severity, filename)
            return True
        return False

    def process_frame(self, frame, enable_zone: bool = True):
        results = self.model.track(frame, conf=self.conf_threshold, persist=True, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        class_names = results.names
        annotated = frame.copy()

        zone, zone_annotator = self._get_danger_zone(frame.shape)
        if enable_zone:
            annotated = zone_annotator.annotate(scene=annotated, label="RESTRICTED DANGER ZONE")

        helmet_count = 0
        no_helmet_count = 0
        person_count = 0
        zone_breaches = 0

        if len(detections) > 0:
            tracker_ids = detections.tracker_id if detections.tracker_id is not None else [0] * len(detections)
            in_zone_mask = zone.trigger(detections=detections) if enable_zone else [False] * len(detections)

            labels = []
            for idx, (class_id, conf, tid, in_zone) in enumerate(
                zip(detections.class_id, detections.confidence, tracker_ids, in_zone_mask)
            ):
                cls_name = class_names[int(class_id)]
                tid_int = int(tid) if tid is not None else 0

                if cls_name == "Helmet":
                    helmet_count += 1
                elif cls_name == "Non-Helmet":
                    no_helmet_count += 1
                    self._trigger_alert(annotated, tid_int, "NO_HELMET", "HIGH")
                elif cls_name == "Person":
                    person_count += 1
                    if enable_zone and in_zone:
                        zone_breaches += 1
                        self._trigger_alert(annotated, tid_int, "DANGER_ZONE_BREACH", "CRITICAL")

                labels.append(f"#{tid_int} {cls_name} {conf:.2f}")

            annotated = self.box_annotator.annotate(scene=annotated, detections=detections)
            annotated = self.label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

        total_head_checks = helmet_count + no_helmet_count
        compliance_rate = round((helmet_count / total_head_checks) * 100, 1) if total_head_checks > 0 else 100.0

        stats = {
            "persons": person_count,
            "helmets": helmet_count,
            "no_helmets": no_helmet_count,
            "zone_breaches": zone_breaches,
            "compliance_rate": compliance_rate
        }
        return annotated, stats
