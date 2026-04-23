"""
classical_detector.py
---------------------
Classical foreground detection using OpenCV background subtractors.

Two methods are provided for comparison:
  1. MOG2 (Mixture of Gaussians v2) — adaptive background model,
     handles gradual lighting changes and camera jitter well.
  2. Color/HSV masking — useful for specific objects with known colors.

Both return detections in the same format as YOLODetector:
    [[x1, y1, x2, y2, confidence], ...]
"""

import cv2
import numpy as np


class BackgroundSubtractionDetector:
    """
    MOG2-based foreground object detector.
    """

    def __init__(self, min_area=500, learning_rate=-1, history=500, var_threshold=16):
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=True,   # shadows get value 127 instead of 255
        )
        self.min_area = min_area
        self.learning_rate = learning_rate

        # Morphological kernels for noise removal
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame):
        """
        Run background subtraction on a RGB frame.

        Returns:
            detections (list): [[x1, y1, x2, y2, confidence], ...]
            labels     (list): all "person" (BGSub doesn't classify)
        """
        # Foreground mask: 255=foreground, 127=shadow, 0=background
        fg_mask = self.subtractor.apply(frame, learningRate=self.learning_rate)

        # Discard shadows (127) — keep only certain foreground (255)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphological ops: close gaps within objects, remove small noise
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel_close)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  self.kernel_open)

        # Find connected components
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections, labels = [], []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            # Use normalised area as a proxy confidence score
            conf = min(area / 5000.0, 1.0)
            detections.append([float(x), float(y), float(x + w), float(y + h), conf])
            labels.append("person")

        return detections, labels


class ColorMaskDetector:
    """
    HSV color-range detector for objects with distinctive colors.
    """

    # Pre-defined color profiles
    PROFILES = {
        "tennis_ball": {
            "hsv_lower": (25, 80, 80),
            "hsv_upper": (45, 255, 255),
            "label": "ball",
        },
        "white_ball": {
            "hsv_lower": (0, 0, 200),
            "hsv_upper": (180, 40, 255),
            "label": "ball",
        },
        "orange_ball": {
            "hsv_lower": (5, 150, 150),
            "hsv_upper": (20, 255, 255),
            "label": "ball",
        },
    }

    def __init__(self, hsv_lower=(25, 80, 80), hsv_upper=(45, 255, 255),
                 min_area=100, label="ball"):
        self.hsv_lower = np.array(hsv_lower)
        self.hsv_upper = np.array(hsv_upper)
        self.min_area  = min_area
        self.label     = label
        self.kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    @classmethod
    def from_profile(cls, profile_name, **kwargs):
        """Convenience: ColorMaskDetector.from_profile('tennis_ball')."""
        p = cls.PROFILES[profile_name]
        return cls(
            hsv_lower=p["hsv_lower"],
            hsv_upper=p["hsv_upper"],
            label=p["label"],
            **kwargs,
        )

    def detect(self, frame):
        """
        Run color masking on a RGB frame.

        Returns:
            detections (list): [[x1, y1, x2, y2, confidence], ...]
            labels     (list): all self.label
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections, labels = [], []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            conf = min(area / 1000.0, 1.0)
            detections.append([float(x), float(y), float(x + w), float(y + h), conf])
            labels.append(self.label)

        return detections, labels
