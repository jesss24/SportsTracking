"""
mot_tracker.py
--------------
Multi-Object Tracker (MOT) implementing the SORT framework with
closed-loop extension: trajectory predictions are fed
back into the association cost matrix to handle occlusion better.

Pipeline per frame:
  1. Predict all existing tracks one step forward (Kalman predict).
  2. Compute cost matrix between detections and track predictions.
     Cost = IoU distance + (optional) prediction-guided term.
  3. Solve assignment with the Hungarian algorithm (scipy).
  4. Update matched tracks; create new tracks for unmatched detections;
     mark unmatched tracks as lost.
  5. Delete tracks that have been lost for too long.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from trackers.kalman_tracker import KalmanBoxTracker

def compute_iou(box_a, box_b):
    """
    Compute Intersection-over-Union between two boxes.
    Each box is [x1, y1, x2, y2].
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter + 1e-6
    return inter / union


def iou_matrix(detections, predictions):
    """
    Build an IoU matrix of shape (N_det, N_pred).
    Args:
        detections: list of [x1,y1,x2,y2]
        predictions: list of [x1,y1,x2,y2]
    Returns:
        np.ndarray of shape (len(detections), len(predictions))
    """
    matrix = np.zeros((len(detections), len(predictions)), dtype=float)
    for i, det in enumerate(detections):
        for j, pred in enumerate(predictions):
            matrix[i, j] = compute_iou(det, pred)
    return matrix


#Hungarian assignment

def associate_detections_to_tracks(detections, trackers,
                                   iou_threshold=0.3,
                                   use_prediction_cost=True,
                                   n_predict_frames=5):
    """
    Match detections to existing tracks using IoU + optional
    prediction-guided cost.

    Novel contribution: when use_prediction_cost=True, we also
    compute IoU between each detection and the n-frame-ahead
    predictions of each track. A detection that aligns with a
    track's predicted future position is more likely to be a
    re-appearance after occlusion, so we boost its match score.

    Args:
        detections (list): [x1,y1,x2,y2] from detector this frame.
        trackers (list): active KalmanBoxTracker objects.
        iou_threshold (float): minimum IoU to accept an assignment.
        use_prediction_cost (bool): enable closed-loop prediction term.
        n_predict_frames (int): how far ahead to look for prediction cost.

    Returns:
        matches       : list of (det_idx, trk_idx) pairs
        unmatched_det : list of detection indices with no match
        unmatched_trk : list of tracker indices with no match
    """
    if len(trackers) == 0:
        return [], list(range(len(detections))), []

    #Current predicted positions
    trk_boxes = [t.get_state() for t in trackers]

    #Primary cost: IoU with current predicted box
    cost = 1.0 - iou_matrix(detections, trk_boxes)  # lower = better match

    #Secondary cost: closed-loop prediction term
    # or each tracker, get its N-frame-ahead prediction and compute
    #IoU with each detection. If a detection overlaps with where the
    #track will be, it's likely the same object re-appearing.
    if use_prediction_cost and n_predict_frames > 0:
        for j, trk in enumerate(trackers):
            future_preds = trk.predict_future(n_predict_frames)
            #Use the farthest prediction to represent "occlusion zone"
            future_box = future_preds[-1]
            for i, det in enumerate(detections):
                future_iou = compute_iou(det, future_box)
                #Blend: primary cost - small bonus for future alignment
                cost[i, j] -= 0.15 * future_iou

    #Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost)

    matches, unmatched_det, unmatched_trk = [], [], []

    matched_set = set()
    for r, c in zip(row_ind, col_ind):
        if (1.0 - cost[r, c]) >= iou_threshold:
            matches.append((r, c))
            matched_set.add(c)
        else:
            unmatched_det.append(r)

    for i in range(len(detections)):
        if i not in [m[0] for m in matches] and i not in unmatched_det:
            unmatched_det.append(i)

    for j in range(len(trackers)):
        if j not in [m[1] for m in matches]:
            unmatched_trk.append(j)

    return matches, unmatched_det, unmatched_trk

class MOTTracker:
    """
    Multi-object tracker.

    Args:
        max_age (int): Frames a track can go unmatched before deletion.
            Higher = more tolerant of occlusion; lower = fewer ghost tracks.
        min_hits (int): Minimum matched frames before a track is reported.
            Filters out spurious one-frame detections.
        iou_threshold (float): IoU cutoff for valid assignment.
        use_gravity (bool): Apply gravity to ball tracks.
        gravity (float): Pixels/frame^2 downward acceleration.
        use_prediction_cost (bool): Enable closed-loop prediction in association.
        n_predict_frames (int): How many frames ahead to predict for association.
        ball_labels (set): Class labels treated as balls
    """

    def __init__(
        self,
        max_age=30,
        min_hits=3,
        iou_threshold=0.3,
        use_gravity=True,
        gravity=0.5,
        use_prediction_cost=True,
        n_predict_frames=5,
        ball_labels=None,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.use_gravity = use_gravity
        self.gravity = gravity
        self.use_prediction_cost = use_prediction_cost
        self.n_predict_frames = n_predict_frames
        self.ball_labels = ball_labels or {"sports ball", "ball", "frisbee"}

        self.trackers = []
        self.frame_count = 0

    def update(self, detections, labels=None):
        """
        Process one frame of detections.

        Args:
            detections (list): Each element is [x1, y1, x2, y2, confidence].
            labels (list): Corresponding class label strings (optional).

        Returns:
            List of dicts, one per active track:
                {
                  'id'         : track ID (int),
                  'bbox'       : [x1, y1, x2, y2],
                  'label'      : class label,
                  'velocity'   : (vx, vy),
                  'future'     : list of N predicted future bboxes,
                  'hit_streak' : consecutive matched frames,
                }
        """
        self.frame_count += 1
        if labels is None:
            labels = ["object"] * len(detections)

        det_boxes = [d[:4] for d in detections]

        #Predict all existing tracks
        for trk in self.trackers:
            trk.predict()

        #Associate detections to tracks
        matches, unmatched_det, unmatched_trk = associate_detections_to_tracks(
            det_boxes,
            self.trackers,
            iou_threshold=self.iou_threshold,
            use_prediction_cost=self.use_prediction_cost,
            n_predict_frames=self.n_predict_frames,
        )

        #Update matched tracks
        for det_idx, trk_idx in matches:
            self.trackers[trk_idx].update(det_boxes[det_idx])
            self.trackers[trk_idx].hit_streak += 1

        #Create new tracks for unmatched detections
        for det_idx in unmatched_det:
            label = labels[det_idx]
            is_ball = label in self.ball_labels
            new_trk = KalmanBoxTracker(
                bbox=det_boxes[det_idx],
                use_gravity=self.use_gravity and is_ball,
                gravity=self.gravity,
                label=label,
            )
            self.trackers.append(new_trk)

        #Mark unmatched tracks
        for trk_idx in unmatched_trk:
            self.trackers[trk_idx].hit_streak = 0

        #Remove dead tracks
        self.trackers = [
            t for t in self.trackers
            if t.time_since_update <= self.max_age
        ]

        #Build output: only report confirmed tracks
        results = []
        for trk in self.trackers:
            if trk.hits >= self.min_hits or self.frame_count <= self.min_hits:
                future = trk.predict_future(self.n_predict_frames)
                results.append({
                    "id":          trk.obj_id,
                    "bbox":        trk.get_state().tolist(),
                    "label":       trk.label,
                    "velocity":    trk.get_velocity(),
                    "future":      [f.tolist() for f in future],
                    "hit_streak":  trk.hit_streak,
                    "time_since_update": trk.time_since_update,
                })

        return results
