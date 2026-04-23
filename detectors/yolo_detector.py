"""
yolo_detector.py
----------------
Wraps Ultralytics YOLOv8 for sports object detection.

Returns detections in the unified format used by MOTTracker:
    [[x1, y1, x2, y2, confidence], ...]
with a parallel list of label strings.

Sports-relevant COCO classes filtered by default:
  - 0: person
  - 32: sports ball
  - 38: tennis racket
  - 37: sports ball (alternate)
"""

from ultralytics import YOLO
import numpy as np


# COCO class IDs relevant to sports tracking
SPORTS_CLASS_IDS = {0, 32, 37, 38}

COCO_NAMES = {
    0: "person",
    32: "sports ball",
    37: "sports ball",
    38: "tennis racket",
}


class YOLODetector:
    """
    YOLOv8-based detector.
    """

    def __init__(
        self,
        model_path="yolov8n.pt",
        conf_threshold=0.4,
        iou_threshold=0.3,
        classes=None,
        device="cpu",
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes if classes is not None else SPORTS_CLASS_IDS
        self.device = device

    def detect(self, frame):
        """
        Run detection on a single RGB frame (numpy array).

        Returns:
            detections (list): [[x1, y1, x2, y2, conf], ...]
            labels     (list): class label strings, same order
        """
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=list(self.classes),
            device=self.device,
            verbose=False,
        )[0]

        detections, labels = [], []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append([x1, y1, x2, y2, conf])
            labels.append(COCO_NAMES.get(cls_id, "object"))

        return detections, labels
