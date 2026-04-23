"""
visualizer.py
-------------
Drawing utilities for overlaying tracking results on video frames.

Draws:
  - Bounding boxes with unique colors per track ID
  - Track ID labels
  - Velocity arrows
  - Predicted future trajectory
  - Optional heatmap accumulation
"""

import cv2
import numpy as np
from collections import defaultdict


def _id_color(track_id):
    """
    Generate a consistent RGB color for a given track ID.
    Uses a hash so the same ID always gets the same color.
    """
    np.random.seed(track_id * 37 + 13)
    color = tuple(int(c) for c in np.random.randint(50, 230, 3))
    np.random.seed(None)
    return color


class Visualizer:
    """
    Draws tracking results onto video frames.

    Args:
        draw_future (bool): Draw predicted future trajectory dots.
        draw_velocity (bool): Draw velocity arrow on each box.
        draw_trail (bool): Draw historical position trail.
        trail_length (int): Number of past positions to show.
        future_alpha (float): Opacity of predicted path (0–1).
    """

    def __init__(
        self,
        draw_future=True,
        draw_velocity=True,
        draw_trail=True,
        trail_length=20,
        future_alpha=0.6,
    ):
        self.draw_future  = draw_future
        self.draw_velocity = draw_velocity
        self.draw_trail   = draw_trail
        self.trail_length = trail_length
        self.future_alpha = future_alpha

        # Per-ID history of center positions for trail drawing
        self.trails = defaultdict(list)

        # Heatmap accumulator
        self._heatmap = None

    def draw_frame(self, frame, track_results, frame_idx=None):
        """
        Overlay all tracking info on a copy of the frame.

        Args:
            frame (np.ndarray): RGB image.
            track_results (list): Output of MOTTracker.update().
            frame_idx (int): Optional frame number for HUD display.

        Returns:
            np.ndarray: Annotated RGB image.
        """
        out = frame.copy()
        overlay = frame.copy() # for alpha-blended future paths

        for trk in track_results:
            tid   = trk["id"]
            bbox  = trk["bbox"]
            label = trk["label"]
            vx, vy = trk["velocity"]
            future = trk.get("future", [])
            color = _id_color(tid)

            x1, y1, x2, y2 = [int(v) for v in bbox]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            #Bounding box
            thickness = 3 if trk.get("hit_streak", 0) > 3 else 1
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

            #Label + ID
            tag = f"ID:{tid} {label}"
            if trk.get("time_since_update", 0) > 0:
                tag += f" (lost {trk['time_since_update']}f)"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(out, tag, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            #Velocity arrow
            if self.draw_velocity:
                scale = 5.0
                tip_x = int(cx + vx * scale)
                tip_y = int(cy + vy * scale)
                cv2.arrowedLine(out, (cx, cy), (tip_x, tip_y), color, 2, tipLength=0.3)

            #Historical trail
            self.trails[tid].append((cx, cy))
            if len(self.trails[tid]) > self.trail_length:
                self.trails[tid].pop(0)
            if self.draw_trail and len(self.trails[tid]) > 1:
                pts = self.trails[tid]
                for k in range(1, len(pts)):
                    alpha_k = k / len(pts)
                    faded = tuple(int(c * alpha_k) for c in color)
                    cv2.line(out, pts[k-1], pts[k], faded, 2)

            #Predicted future trajectory
            if self.draw_future and future:
                for fut_bbox in future:
                    fx1, fy1, fx2, fy2 = [int(v) for v in fut_bbox]
                    fcx = (fx1 + fx2) // 2
                    fcy = (fy1 + fy2) // 2
                    cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), color, 1)
                    cv2.circle(overlay, (fcx, fcy), 3, color, -1)

            if self._heatmap is not None:
                h, w = self._heatmap.shape[:2]
                if 0 <= cx < w and 0 <= cy < h:
                    cv2.circle(self._heatmap, (cx, cy), 15, (1,), -1)

        # Blend future path overlay
        if self.draw_future:
            out = cv2.addWeighted(overlay, self.future_alpha, out, 1 - self.future_alpha, 0)

        # HUD: frame counter
        if frame_idx is not None:
            cv2.putText(out, f"Frame: {frame_idx}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        return out

    def init_heatmap(self, height, width):
        self._heatmap = np.zeros((height, width), dtype=np.float32)

    def get_heatmap_image(self):
        if self._heatmap is None:
            return None
        norm = cv2.normalize(self._heatmap, None, 0, 255, cv2.NORM_MINMAX)
        norm = norm.astype(np.uint8)
        return cv2.applyColorMap(norm, cv2.COLORMAP_JET)
