"""Image-space stud candidates and conservative, non-metric contact footprints."""
import cv2
import numpy as np


def detect_studs(image, masks, *, multi_contrast=False, color_contrast=False):
    """Fit visible elliptical rims inside SAM instances; never synthesize studs."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresholds = ((20,60),(40,110),(80,160)) if multi_contrast else ((40,110),)
    contours = []
    channels=[gray]
    if color_contrast:
        # Generic channel/lighting diversity, never a threshold for a named color.
        channels.extend(cv2.split(image))
        channels.append(cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8)).apply(gray))
    for channel in channels:
        for low,high in thresholds:
            edges = cv2.Canny(channel, low, high)
            found, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            contours.extend(found)
    candidates = []
    h, w = gray.shape
    for contour in contours:
        if len(contour) < 12:
            continue
        (x, y), (a, b), angle = cv2.fitEllipse(contour)
        if not (4 <= a <= b <= min(h, w)*.12 and .38 <= a/b <= 1):
            continue
        area_ratio=cv2.contourArea(contour)/(np.pi*a*b/4)
        if not multi_contrast and area_ratio < .65:
            continue
        if not (0 <= round(x) < w and 0 <= round(y) < h):
            continue
        membership = [i for i, mask in enumerate(masks) if mask[round(y), round(x)]]
        if not membership:
            continue
        # A rim needs contour support around the fitted ellipse, not a short arc.
        p = contour[:, 0].astype(float)-[x, y]
        theta = np.deg2rad(angle)
        u = (p[:, 0]*np.cos(theta)+p[:, 1]*np.sin(theta))/(a/2)
        v = (-p[:, 0]*np.sin(theta)+p[:, 1]*np.cos(theta))/(b/2)
        residual = float(np.median(np.abs(np.hypot(u, v)-1)))
        if residual > (.12 if color_contrast else .18):
            continue
        if area_ratio < .65:
            # An open Canny ring has almost zero enclosed contour area. Require
            # broad angular edge support instead of filling the missing arc.
            angles=np.mod(np.arctan2(v,u),2*np.pi)
            bins=np.floor(angles*24/(2*np.pi)).astype(int)
            if residual>.12 or len(np.unique(bins))<20:
                continue
        candidates.append(dict(center=[x, y], axes=[a, b], angle=angle,
                               instance=membership[0], residual=residual))
    candidates.sort(key=lambda s: s['residual'])
    kept = []
    for item in candidates:
        if any(np.linalg.norm(np.array(item['center'])-s['center']) <
               max(item['axes'][1], s['axes'][1])*.55 for s in kept):
            continue
        kept.append(item)
    kept.sort(key=lambda s: (s['center'][1], s['center'][0]))
    return [dict(id=i, **s) for i, s in enumerate(kept)]


def contact_geometry(candidates, ids, shape, *, scale_consistent=False):
    """Accept a four-stud planar cell, reject duplicates and degenerate selections.

    This establishes image geometry only, not identity, depth or attachment.
    """
    if len(ids) != 4 or len(set(ids)) != 4:
        return dict(valid=False, reason='need_four_distinct_visible_studs')
    lookup = {s['id']: s for s in candidates}
    if any(i not in lookup for i in ids):
        return dict(valid=False, reason='unknown_stud_id')
    items = [lookup[i] for i in ids]
    pts = np.array([s['center'] for s in items], np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    if len(hull) != 4 or cv2.contourArea(hull) < 25:
        return dict(valid=False, reason='degenerate_contact_cell')
    lengths = np.linalg.norm(np.roll(hull, -1, axis=0)-hull, axis=1)
    if lengths.min() < 5 or lengths.max()/lengths.min() > 4:
        return dict(valid=False, reason='implausible_cell_aspect')
    # A perspective square maps to four corners; extending it is only a 2D proxy.
    canonical = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    matrix = cv2.getPerspectiveTransform(canonical, hull)
    outer = np.float32([[[-.5, -.5], [1.5, -.5], [1.5, 1.5], [-.5, 1.5]]])
    footprint = cv2.perspectiveTransform(outer, matrix)[0]
    h, w = shape[:2]
    if not np.isfinite(footprint).all() or np.any(footprint < 0) or np.any(footprint >= [w, h]):
        return dict(valid=False, reason='footprint_outside_image')
    # Non-neighbor selections must not jump over another observed stud.
    inside = [s['id'] for s in candidates if s['id'] not in ids and
              (not scale_consistent or s['axes'][1]>=.65*min(item['axes'][1] for item in items)) and
              cv2.pointPolygonTest(hull, tuple(s['center']), False) >= 0]
    if inside:
        return dict(valid=False, reason='selection_spans_other_studs')
    return dict(valid=True, reason='image_space_contact_cell', studIds=ids,
                centers=pts.tolist(), polygon=footprint.tolist(),
                calibrated=False, physicalCompletion=False)


def annotate(image, candidates, selected=(), polygon=None):
    out = image.copy()
    if polygon is not None:
        poly = np.round(polygon).astype(np.int32)
        layer = out.copy()
        cv2.fillPoly(layer, [poly], (30, 205, 255))
        out = cv2.addWeighted(out, .82, layer, .18, 0)
        cv2.polylines(out, [poly], True, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.polylines(out, [poly], True, (30, 205, 255), 2, cv2.LINE_AA)
    for s in candidates:
        x, y = np.round(s['center']).astype(int)
        chosen = s['id'] in selected
        color = (40, 235, 255) if chosen else (255, 210, 30)
        ellipse = (tuple(s['center']), tuple(s['axes']), s['angle'])
        cv2.ellipse(out, ellipse, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.ellipse(out, ellipse, color, 2, cv2.LINE_AA)
        label = str(s['id'])
        cv2.putText(out, label, (x+4, y-3), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (x+4, y-3), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
    return out
