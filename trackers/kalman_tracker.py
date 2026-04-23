"""
kalman_tracker.py
-----------------
Kalman filter-based single-object tracker.

State vector: [x, y, w, h, vx, vy, vw, vh]
  - (x, y): center of bounding box
  - (w, h): width and height
  - (vx, vy, vw, vh): velocities
"""

import numpy as np
from filterpy.kalman import KalmanFilter


class KalmanBoxTracker:
    """
    Tracks a single object using a Kalman filter.

    The state is an 8-dimensional vector:
        [x, y, w, h, vx, vy, vw, vh]

    Args:
        bbox (array-like): Initial bounding box [x1, y1, x2, y2].
        obj_id (int): Unique track ID.
        use_gravity (bool): If True, applies a downward acceleration
            term to vy each step. Useful for ball tracking.
        gravity (float): Pixels/frame^2 downward acceleration.
            Typical value: 0.5–2.0 depending on video resolution/fps.
        label (str): Object class label.
    """

    count = 0

    def __init__(self, bbox, obj_id=None, use_gravity=False, gravity=0.5, label="object"):
        self.kf = KalmanFilter(dim_x=8, dim_z=4)

        #State transition matrix F
        self.kf.F = np.eye(8)
        for i in range(4):
            self.kf.F[i, i + 4] = 1

        #Measurement matrix H
        self.kf.H = np.zeros((4, 8))
        self.kf.H[:4, :4] = np.eye(4)

        #Measurement noise R
        self.kf.R *= 10.0
        self.kf.R[2:, 2:] *= 10.0  # w, h less reliable

        #Process noise Q
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        #Initial covariance P
        self.kf.P[4:, 4:] *= 1000.0  # high uncertainty in velocity initially
        self.kf.P *= 10.0

        #Initialize state from first detection
        self.kf.x[:4] = self._bbox_to_state(bbox)

        self.use_gravity = use_gravity
        self.gravity = gravity  # pixels/frame^2

        self.obj_id = obj_id if obj_id is not None else KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.label = label
        self.age = 0
        self.hits = 0
        self.hit_streak = 0
        self.time_since_update = 0

        self.history = []
        self.predicted_path = []


    # Coordinate helpers
    @staticmethod
    def _bbox_to_state(bbox):
        """Convert [x1,y1,x2,y2] → [cx, cy, w, h]."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w  = x2 - x1
        h  = y2 - y1
        return np.array([[cx], [cy], [w], [h]], dtype=float)

    @staticmethod
    def _state_to_bbox(state):
        """Convert [cx, cy, w, h, ...] → [x1,y1,x2,y2]."""
        s = np.array(state).flatten()
        cx, cy, w, h = float(s[0]), float(s[1]), float(s[2]), float(s[3])
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        return np.array([x1, y1, x2, y2], dtype=float)

    #KF operations

    def predict(self):
        """
        Advance the Kalman filter one step.
        Applies gravity to vy (index 5) if enabled.
        Returns predicted [x1,y1,x2,y2].
        """
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] = 0.0
        if (self.kf.x[7] + self.kf.x[3]) <= 0:
            self.kf.x[7] = 0.0

        self.kf.predict()

        if self.use_gravity:
            self.kf.x[5] += self.gravity

        self.age += 1
        self.time_since_update += 1
        return self._state_to_bbox(self.kf.x)

    def update(self, bbox):
        """
        Correct the Kalman filter with a matched detection.
        Args:
            bbox: [x1, y1, x2, y2] from detector.
        """
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        measurement = self._bbox_to_state(bbox)
        self.kf.update(measurement)
        self.history.append(bbox)

    def get_state(self):
        """Return current estimated bounding box [x1,y1,x2,y2]."""
        return self._state_to_bbox(self.kf.x)

    def get_velocity(self):
        """Return current estimated [vx, vy] in pixel/frame."""
        return float(self.kf.x[4].flatten()[0]), float(self.kf.x[5].flatten()[0])


    #Trajectory prediction

    def predict_future(self, n_frames):
        """
        Predict the bounding box position for the next n_frames frames
        without updating internal state (pure forward simulation).

        This is used two ways:
          1. Visualisation: draw the predicted path on screen.
          2. Association: feed future position estimates back into
             the Hungarian matching cost matrix during occlusion.

        Args:
            n_frames (int): How many frames ahead to predict.
        Returns:
            list of np.ndarray, each [x1,y1,x2,y2].
        """
        state = self.kf.x.copy()
        F = self.kf.F

        predictions = []
        for _ in range(n_frames):
            state = F @ state
            if self.use_gravity:
                state[5] += self.gravity
            bbox = self._state_to_bbox(state)
            predictions.append(bbox)

        self.predicted_path = predictions
        return predictions
