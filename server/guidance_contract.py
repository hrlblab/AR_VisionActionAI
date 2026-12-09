"""Device-independent guidance; coordinates refer to the exact transported image.

The current tracker supplies convex image polygons, not 3D object poses.
"""
import math


def make_guidance(stream_id, protocol_id, frame_id, source_frame_id, state,
                  instruction, kind, label, polygon, width, height, reason):
    if width <= 0 or height <= 0 or not stream_id or not protocol_id:
        raise ValueError('Missing guidance image/session context')
    points = []
    if polygon is not None:
        points = [dict(x=float(p[0])/width, y=float(p[1])/height) for p in polygon]
        if not 3 <= len(points) <= 128 or any(
            not math.isfinite(v) or not 0 <= v <= 1 for p in points for v in p.values()
        ):
            # Do not clamp unreliable geometry into a convincing on-screen target.
            points = []
            reason = 'invalid_target_geometry'
    return dict(schemaVersion=1, streamId=stream_id, protocolId=protocol_id,
                frameId=frame_id, evidenceFrameId=source_frame_id,
                coordinateSpace='image-normalized-top-left',
                state=-1 if state is None else state, instruction=instruction,
                kind=kind, label=label, visible=bool(points), polygon=points,
                reason=reason, physicalCompletion=False)
