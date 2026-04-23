"""
run_tracker_sportsmot.py
------------------------
Usage:
    python run_tracker_sportsmot.py --seq path/to/VIDEO_NAME1
"""

import argparse
import cv2
import os
import sys
import time
import configparser
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detectors.yolo_detector import YOLODetector
from detectors.classical_detector import BackgroundSubtractionDetector
from trackers.mot_tracker import MOTTracker
from evaluation.metrics import MOTAccumulator, print_metrics, compute_trajectory_errors
from utils.visualizer import Visualizer

def load_gt(gt_path):
    """
    Load SportsMOT ground truth file (MOT Challenge format).

    Each line: frame_id, track_id, x, y, w, h, conf, class, visibility
    (x, y, w, h) are in top-left + width/height format.

    Returns:
        dict mapping frame_id (int) → list of (track_id, [x1,y1,x2,y2])
    """
    gt = {}
    if not os.path.exists(gt_path):
        print(f"[WARN] No GT file found at {gt_path} — skipping evaluation.")
        return gt

    with open(gt_path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_id  = int(parts[0])
            track_id  = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            conf      = float(parts[6]) if len(parts) > 6 else 1.0
            if conf == 0:       # ignore marked-as-invalid annotations
                continue
            bbox = [x, y, x + w, y + h]
            gt.setdefault(frame_id, []).append((track_id, bbox))

    return gt


def load_seqinfo(seq_path):
    """Read seqinfo.ini for fps, image size, sequence length."""
    ini_path = os.path.join(seq_path, "seqinfo.ini")
    info = {"fps": 25, "width": 1920, "height": 1080, "seqLength": 0, "name": "unknown"}
    if os.path.exists(ini_path):
        cfg = configparser.ConfigParser()
        cfg.read(ini_path)
        s = cfg["Sequence"]
        info["fps"]       = float(s.get("frameRate", 25))
        info["width"]     = int(s.get("imWidth", 1920))
        info["height"]    = int(s.get("imHeight", 1080))
        info["seqLength"] = int(s.get("seqLength", 0))
        info["name"]      = s.get("name", "unknown")
    return info


def run(args):
    #Sequence info
    seq_path = args.seq
    info     = load_seqinfo(seq_path)
    img_dir  = os.path.join(seq_path, "img1")
    gt_path  = os.path.join(seq_path, "gt", "gt.txt")

    print(f"\n[INFO] Sequence : {info['name']}")
    print(f"       Size     : {info['width']}x{info['height']}")
    print(f"       FPS      : {info['fps']}")
    print(f"       Length   : {info['seqLength']} frames")

    #Frame list
    frames = sorted([
        f for f in os.listdir(img_dir) if f.endswith(".jpg")
    ])
    if args.max_frames > 0:
        frames = frames[:args.max_frames]
    print(f"       Processing: {len(frames)} frames\n")

    #Ground truth
    gt = load_gt(gt_path)

    #Components
    if args.detector == "yolo":
        detector = YOLODetector(model_path=args.yolo_model,
                                conf_threshold=args.conf,
                                device=args.device)
    else:
        detector = BackgroundSubtractionDetector()

    tracker = MOTTracker(
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_thresh,
        use_gravity=args.gravity,
        gravity=args.gravity_val,
        use_prediction_cost=not args.no_pred_cost,
        n_predict_frames=args.n_predict,
    )
    visualizer  = Visualizer(draw_future=not args.no_future)
    accumulator = MOTAccumulator(iou_threshold=0.5)

    visualizer.init_heatmap(info["height"], info["width"])

    #Output video
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{info['name']}_tracked.mp4")
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    writer   = cv2.VideoWriter(out_path, fourcc, info["fps"],
                               (info["width"], info["height"]))

    #Main loop
    t_detect, t_track = 0.0, 0.0

    for frame_idx, fname in enumerate(tqdm(frames, desc="Tracking"), start=1):
        frame = cv2.imread(os.path.join(img_dir, fname))
        if frame is None:
            continue

        # Detection
        t0 = time.perf_counter()
        dets, labels = detector.detect(frame)
        t_detect += time.perf_counter() - t0

        # Tracking
        t0 = time.perf_counter()
        results = tracker.update(dets, labels)
        t_track += time.perf_counter() - t0

        # Evaluation (if GT available)
        if frame_idx in gt:
            gt_ids   = [g[0] for g in gt[frame_idx]]
            gt_boxes = [g[1] for g in gt[frame_idx]]
            clean_results = []
            for r in results:
                b = np.array(r["bbox"]).flatten()
                clean_results.append({**r, "bbox": [float(v) for v in b[:4]]})
            accumulator.update(gt_boxes, gt_ids, clean_results)

        # Visualise
        vis = visualizer.draw_frame(frame, results, frame_idx)
        writer.write(vis)

        if args.show:
            cv2.imshow("SportsMOT Tracker", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    writer.release()
    cv2.destroyAllWindows()

    #Results
    print(f"\n[Output] {out_path}")

    heatmap = visualizer.get_heatmap_image()
    if heatmap is not None:
        hm_path = os.path.join(args.output_dir, f"{info['name']}_heatmap.png")
        cv2.imwrite(hm_path, heatmap)
        print(f"[Output] {hm_path}")

    n = len(frames)
    print(f"\n[Timing] Detection: {t_detect:.1f}s ({n/max(t_detect,1e-6):.1f} fps)")
    print(f"[Timing] Tracking:  {t_track:.1f}s  ({n/max(t_track,1e-6):.1f} fps)")

    if gt:
        mot_metrics = accumulator.compute()
        print_metrics(mot_metrics)
    else:
        print("\n[INFO] No GT found — skipping MOTA evaluation.")


# CLI
def parse_args():
    p = argparse.ArgumentParser(description="SportsMOT sequence tracker")
    p.add_argument("--seq",        required=True,
                   help="Path to sequence folder (contains img1/ and seqinfo.ini)")
    p.add_argument("--output_dir", default="output")
    p.add_argument("--show",       action="store_true")
    p.add_argument("--max_frames", type=int, default=0)

    p.add_argument("--detector",   default="yolo", choices=["yolo", "bgsub"])
    p.add_argument("--yolo_model", default="yolov8n.pt")
    p.add_argument("--conf",       type=float, default=0.3)
    p.add_argument("--device",     default="cpu")

    p.add_argument("--max_age",    type=int,   default=30)
    p.add_argument("--min_hits",   type=int,   default=3)
    p.add_argument("--iou_thresh", type=float, default=0.3)

    p.add_argument("--gravity",     action="store_true")
    p.add_argument("--gravity_val", type=float, default=0.5)
    p.add_argument("--n_predict",   type=int,   default=10)
    p.add_argument("--no_pred_cost",action="store_true")
    p.add_argument("--no_future",   action="store_true")

    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
