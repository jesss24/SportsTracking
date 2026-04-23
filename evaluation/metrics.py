"""
metrics.py
----------
Evaluation metrics for MOT system.
"""

import numpy as np
from collections import defaultdict

def _iou(a, b):
    a = [float(v) for v in a]
    b = [float(v) for v in b]
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area_a + area_b - inter + 1e-6)

class MOTAccumulator:
    """
    Accumulates per-frame tracking results and ground-truth annotations
    to compute aggregate MOT metrics at the end of a sequence.
    """

    def __init__(self, iou_threshold=0.5):
        self.iou_threshold = iou_threshold
        self.reset()

    def reset(self):
        self.total_gt      = 0
        self.total_fp      = 0
        self.total_fn      = 0
        self.total_idsw    = 0
        self.prev_matches  = {}

    def update(self, gt_boxes, gt_ids, track_results):
        """
        Process one frame.

        Args:
            gt_boxes   : list of [x1,y1,x2,y2] ground-truth boxes.
            gt_ids     : list of int ground-truth IDs (same order as gt_boxes).
            track_results: list of dicts from MOTTracker.update()
        """
        trk_boxes = [t["bbox"] for t in track_results]
        trk_ids   = [t["id"]   for t in track_results]

        n_gt  = len(gt_boxes)
        n_trk = len(trk_boxes)
        self.total_gt += n_gt

        if n_gt == 0 and n_trk == 0:
            return

        #Build IoU matrix
        iou_mat = np.zeros((n_gt, n_trk))
        for i, gb in enumerate(gt_boxes):
            for j, tb in enumerate(trk_boxes):
                iou_mat[i, j] = _iou(gb, tb)

        #Greedy matching
        matched_gt, matched_trk = set(), set()
        current_matches = {}   # gt_id → track_id

        pairs = sorted(
            [(i, j, iou_mat[i, j]) for i in range(n_gt) for j in range(n_trk)],
            key=lambda x: -x[2],
        )
        for i, j, iou_val in pairs:
            if iou_val < self.iou_threshold:
                break
            if i in matched_gt or j in matched_trk:
                continue
            matched_gt.add(i)
            matched_trk.add(j)
            current_matches[gt_ids[i]] = trk_ids[j]

        self.total_fp += n_trk - len(matched_trk)

        self.total_fn += n_gt - len(matched_gt)

        for gt_id, trk_id in current_matches.items():
            if gt_id in self.prev_matches and self.prev_matches[gt_id] != trk_id:
                self.total_idsw += 1

        self.prev_matches = current_matches

    def compute(self):
        """
        Returns dict with MOTA and component metrics.
        """
        if self.total_gt == 0:
            return {"MOTA": 0.0, "FP": 0, "FN": 0, "IDSW": 0, "GT": 0}

        mota = 1.0 - (self.total_fp + self.total_fn + self.total_idsw) / self.total_gt
        return {
            "MOTA":  round(mota, 4),
            "FP":    self.total_fp,
            "FN":    self.total_fn,
            "IDSW":  self.total_idsw,
            "GT":    self.total_gt,
            "Recall": round(1 - self.total_fn / self.total_gt, 4),
            "Precision": round(
                1 - self.total_fp / max(self.total_fp + (self.total_gt - self.total_fn), 1), 4
            ),
        }


#Trajectory prediction metrics
def _center(bbox):
    """[x1,y1,x2,y2] → (cx, cy)."""
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def compute_trajectory_errors(predicted_paths, gt_paths):
    """
    Compute ADE and FDE over a set of trajectory predictions.
    """
    assert len(predicted_paths) == len(gt_paths), \
        "Must have same number of predicted and GT trajectories."

    ades, fdes = [], []

    for pred_traj, gt_traj in zip(predicted_paths, gt_paths):
        n = min(len(pred_traj), len(gt_traj))
        if n == 0:
            continue

        displacements = []
        for t in range(n):
            pred_cx, pred_cy = _center(pred_traj[t])
            gt_cx,   gt_cy   = _center(gt_traj[t])
            dist = np.sqrt((pred_cx - gt_cx)**2 + (pred_cy - gt_cy)**2)
            displacements.append(dist)

        ades.append(np.mean(displacements))
        fdes.append(displacements[-1])

    return {
        "ADE": round(float(np.mean(ades)), 3) if ades else None,
        "FDE": round(float(np.mean(fdes)), 3) if fdes else None,
        "n_trajectories": len(ades),
    }

def print_metrics(mot_metrics, traj_metrics=None):
    print("\n" + "="*45)
    print("  MOT Metrics")
    print("="*45)
    for k, v in mot_metrics.items():
        print(f"  {k:<12}: {v}")
    if traj_metrics:
        print("\n  Trajectory Prediction Metrics")
        print("-"*45)
        for k, v in traj_metrics.items():
            print(f"  {k:<18}: {v}")
    print("="*45 + "\n")
