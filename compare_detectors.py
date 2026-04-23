"""
compare_detectors.py
--------------------
Ablation / comparison script that runs multiple configurations
on the same video and prints a side-by-side metrics table.

Configurations compared:
  A) BGSub + standard SORT (no prediction cost)
  B) BGSub + closed-loop prediction cost
  C) YOLOv8 + standard SORT
  D) YOLOv8 + closed-loop prediction cost

Usage:
    python compare_detectors.py --video path/to/video.mp4 --max_frames 300
"""

import argparse
import cv2
import sys, os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detectors.yolo_detector import YOLODetector
from detectors.classical_detector import BackgroundSubtractionDetector
from trackers.mot_tracker import MOTTracker


def run_config(video_path, detector, use_pred_cost, max_frames, gravity=False):
    cap = cv2.VideoCapture(video_path)
    tracker = MOTTracker(
        use_prediction_cost=use_pred_cost,
        use_gravity=gravity,
    )

    frame_idx   = 0
    total_det   = 0
    total_trk   = 0
    id_set      = set()
    t_start     = time.perf_counter()

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        dets, labels = detector.detect(frame)
        results = tracker.update(dets, labels)
        total_det += len(dets)
        total_trk += len(results)
        for r in results:
            id_set.add(r["id"])
        frame_idx += 1

    elapsed = time.perf_counter() - t_start
    cap.release()

    return {
        "fps":          round(frame_idx / max(elapsed, 1e-6), 1),
        "avg_det/frame": round(total_det / max(frame_idx, 1), 2),
        "avg_trk/frame": round(total_trk / max(frame_idx, 1), 2),
        "total_ids":    len(id_set),
        "frames":       frame_idx,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video",      required=True)
    p.add_argument("--max_frames", type=int, default=300)
    p.add_argument("--yolo_model", default="yolov8n.pt")
    p.add_argument("--device",     default="cpu")
    args = p.parse_args()

    print(f"\nComparing configurations on: {args.video} ({args.max_frames} frames)\n")

    configs = [
        ("BGSub  + SORT (baseline)",    BackgroundSubtractionDetector(), False),
        ("BGSub  + closed-loop pred",   BackgroundSubtractionDetector(), True),
        ("YOLOv8 + SORT (baseline)",    YOLODetector(args.yolo_model, device=args.device), False),
        ("YOLOv8 + closed-loop pred",   YOLODetector(args.yolo_model, device=args.device), True),
    ]

    results = []
    for name, detector, pred_cost in configs:
        print(f"  Running: {name} ...")
        stats = run_config(args.video, detector, pred_cost, args.max_frames)
        results.append((name, stats))

    # Print table
    col_w = 32
    headers = ["Configuration", "FPS", "Avg Det/f", "Avg Trk/f", "Total IDs"]
    sep = "-" * (col_w + 10 * len(headers))
    print(f"\n{sep}")
    print(f"{'Configuration':<{col_w}} {'FPS':>6} {'AvgDet':>8} {'AvgTrk':>8} {'IDs':>7}")
    print(sep)
    for name, s in results:
        print(f"{name:<{col_w}} {s['fps']:>6} {s['avg_det/frame']:>8} "
              f"{s['avg_trk/frame']:>8} {s['total_ids']:>7}")
    print(sep)
    print("\nNote: Fewer IDs with similar tracking = fewer ID switches (better identity consistency).")
    print("      Higher FPS = more suitable for real-time deployment.\n")


if __name__ == "__main__":
    main()
