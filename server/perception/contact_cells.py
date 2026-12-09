"""Enumerate compact neighboring four-stud cells before asking the VLM to choose."""
from itertools import combinations
import cv2
import numpy as np
from perception.stud_geometry import contact_geometry


def enumerate_cells(studs, shape, *, scale_consistent=False):
    if len(studs) > 64:
        return []  # Unbounded clutter is not a reliable contact surface.
    cells = []
    for group in combinations(studs, 4):
        pts = np.float32([s['center'] for s in group])
        hull = cv2.convexHull(pts).reshape(-1, 2)
        if len(hull) != 4:
            continue
        edges = np.roll(hull, -1, axis=0)-hull
        lengths = np.linalg.norm(edges, axis=1)
        if lengths.min() < 8 or lengths.max()/lengths.min() > 2.1:
            continue
        midpoint_error = np.linalg.norm((hull[0]+hull[2]-hull[1]-hull[3])/2)
        if midpoint_error > lengths.min()*.23:
            continue
        if any(abs(np.dot(edges[i], edges[(i+1)%4]) /
                   (lengths[i]*lengths[(i+1)%4])) > .65 for i in range(4)):
            continue
        diameters = [s['axes'][1] for s in group]
        if max(diameters)/min(diameters) > 1.7:
            continue
        pitch_ratio = np.median(lengths)/np.median(diameters)
        if not 1.05 < pitch_ratio < 2.9:
            continue
        geometry = contact_geometry(studs, [s['id'] for s in group], shape,
                                    **({'scale_consistent':True} if scale_consistent else {}))
        if not geometry['valid']:
            continue
        poly = np.float32(geometry['polygon'])
        if not cv2.isContourConvex(poly) or not 2 < cv2.contourArea(poly)/cv2.contourArea(hull) < 7:
            continue
        cells.append(dict(**geometry, center=pts.mean(axis=0).tolist(),
                          latticeResidual=float(midpoint_error/lengths.min())))
    cells.sort(key=lambda c: (c['center'][0], c['center'][1]))
    return [dict(id=i, **cell) for i, cell in enumerate(cells)]


def mask_roi(masks, shape):
    h, w = shape[:2]
    union = np.any(masks, axis=0) if len(masks) else np.zeros((h,w), bool)
    ys, xs = np.where(union)
    if not len(xs):
        return [0, 0, w, h]
    pad = max(12, int(max(xs.max()-xs.min(), ys.max()-ys.min())*.12))
    return [max(0,int(xs.min())-pad), max(0,int(ys.min())-pad),
            min(w,int(xs.max())+pad+1), min(h,int(ys.max())+pad+1)]


def crop_enlarged(image, roi, width=640):
    x0,y0,x1,y1 = roi
    cut = image[y0:y1,x0:x1]
    return cv2.resize(cut, (width, round(cut.shape[0]*width/cut.shape[1])))


def cell_gallery(image, cells, roi):
    # All candidates are rendered with the SAME crop/scale; no hand-picked winner.
    from perception.stud_geometry import annotate
    tiles = []
    for cell in cells:
        overlay = annotate(image, [], polygon=cell['polygon'])
        for center in cell['centers']:
            cv2.circle(overlay, tuple(np.rint(center).astype(int)), 5, (0,0,0), 3)
            cv2.circle(overlay, tuple(np.rint(center).astype(int)), 5, (50,240,255), 1)
        tile = crop_enlarged(overlay, roi, 400)
        label = np.full((36,400,3), (32,27,20), np.uint8)
        cv2.putText(label, f'CELL {cell["id"]}', (12,25), cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        tiles.append(np.vstack([label,tile]))
    if not tiles:
        return crop_enlarged(image,roi)
    cols = min(3,len(tiles))
    rows = (len(tiles)+cols-1)//cols
    h,w = tiles[0].shape[:2]
    result = np.full((rows*h,cols*w,3), (32,27,20), np.uint8)
    for i,tile in enumerate(tiles):
        result[(i//cols)*h:(i//cols+1)*h,(i%cols)*w:(i%cols+1)*w] = tile
    return result
