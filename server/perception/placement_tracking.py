"""Local 2D registration for reviewed placement targets, not a 3D pose solver."""
from dataclasses import dataclass
import cv2
import numpy as np


def points(value):
    result = np.asarray(value, dtype=np.float32).reshape(-1, 2)
    if len(result) < 3 or not np.isfinite(result).all():
        raise ValueError("At least three finite points required")
    return result


def polygon_mask(shape, polygon):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [points(polygon).round().astype(np.int32)], 255)
    return mask


def project(polygon, matrix):
    return cv2.transform(points(polygon)[None], matrix)[0]


def tracker_for_indicator(reference, geometry):
    target = points(geometry['polygon'])
    if geometry.get('kind') in ('remove_object','propose_remove'):
        # Track the selected rigid object, not the table and other blocks in
        # its padded bounding box. Keep all registration/occlusion thresholds.
        anchor = target
    else:
        l, t = target.min(axis=0)-12
        r, b = target.max(axis=0)+12
        l, r = np.clip([l,r],0,reference.shape[1]-1)
        t, b = np.clip([t,b],0,reference.shape[0]-1)
        anchor = [[l,t],[r,t],[r,b],[l,b]]
    return PlacementTracker(reference, anchor, target)


def similarity(a, b, mask):
    a, b = a[mask > 0].astype(float), b[mask > 0].astype(float)
    if len(a) < 30 or min(a.std(), b.std()) < 4:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


@dataclass
class Registration:
    matrix: object = None
    visible: bool = False
    reason: str = "unregistered"
    features: int = 0
    inliers: int = 0
    anchor_score: float = 0
    target_score: float = 0
    residual_px: float = 0

    def metrics(self):
        return {k: v for k, v in vars(self).items() if k != "matrix"}


class VisibilityGate:
    """Hide immediately on failure; require consecutive fresh successes to return."""
    def __init__(self, required=3):
        if required < 1:
            raise ValueError("required must be positive")
        self.required = required
        self.successes = 0
        self.key = None
        self.last_time = None

    def update(self, valid, key, timestamp):
        if not np.isfinite(timestamp):
            self.successes = 0
            self.last_time = None
            return False
        if key != self.key or (self.last_time is not None and
                              (timestamp <= self.last_time or timestamp-self.last_time > .2)):
            self.successes = 0
        self.key, self.last_time = key, timestamp
        self.successes = self.successes+1 if valid else 0
        return self.successes >= self.required


class PlacementTracker:
    """Register every frame directly to the reference; never accumulate drift.

    Anchor and target photometric checks are conservative change detectors, not
    hand segmentation or placement correctness. Repeated studs remain ambiguous.
    """
    def __init__(self, reference, anchor, target):
        self.gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        self.anchor = points(anchor)
        self.target = points(target)
        self.anchor_mask = polygon_mask(self.gray.shape, anchor)
        self.target_mask = polygon_mask(self.gray.shape, target)
        self.features = cv2.goodFeaturesToTrack(self.gray, maxCorners=150,
            qualityLevel=.015, minDistance=7, mask=self.anchor_mask, blockSize=5)
        self.lk = dict(winSize=(25, 25), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))

    def register(self, frame):
        result = Registration()
        if frame is None or frame.shape[:2] != self.gray.shape:
            result.reason = "frame_shape_changed"
            return result
        if self.features is None or len(self.features) < 10:
            result.reason = "insufficient_reference_texture"
            return result
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        forward, fs, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.features, None, **self.lk)
        if forward is None:
            return result
        backward, bs, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, forward, None, **self.lk)
        if backward is None:
            return result
        keep = ((fs.ravel() > 0) & (bs.ravel() > 0) &
                (np.linalg.norm(backward - self.features, axis=2).ravel() < 1.2))
        src, dst = self.features[keep, 0], forward[keep, 0]
        result.features = len(src)
        if len(src) < 10:
            result.reason = "too_few_bidirectional_tracks"
            return result
        matrix, inside = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
            ransacReprojThreshold=2.5, maxIters=2000, confidence=.99)
        if matrix is None or inside is None or not np.isfinite(matrix).all():
            return result
        valid = inside.ravel() > 0
        result.inliers = int(valid.sum())
        if result.inliers < 10 or valid.mean() < .6:
            result.reason = "inconsistent_motion"
            return result
        # Require support over both axes, not a tiny surviving patch on one stud.
        hull = cv2.convexHull(src[valid])
        support = cv2.contourArea(hull) / max(1, cv2.contourArea(self.anchor))
        scale = float(np.linalg.norm(matrix[:, 0]))
        if support < .15 or not .75 <= scale <= 1.3:
            result.reason = "insufficient_spatial_support"
            return result
        result.residual_px = float(np.median(np.linalg.norm(project(src[valid], matrix) - dst[valid], axis=1)))
        target = project(self.target, matrix)
        h, w = gray.shape
        if np.any(target < 1) or np.any(target[:, 0] >= w-1) or np.any(target[:, 1] >= h-1):
            result.reason = "target_outside_frame"
            return result
        aligned = cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        result.anchor_score = similarity(self.gray, aligned, self.anchor_mask)
        result.target_score = similarity(self.gray, aligned, self.target_mask)
        result.matrix = matrix
        if result.anchor_score < .8:
            result.reason = "anchor_appearance_changed"
        elif result.target_score < .72:
            result.reason = "target_changed_or_occluded"
        else:
            result.visible, result.reason = True, "local_2d_registration"
        return result
