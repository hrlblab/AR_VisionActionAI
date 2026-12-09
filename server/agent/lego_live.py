"""Causal online LEGO geometry against a frozen demonstration protocol.

No execution-video reader or cached per-frame predictions exist in this module.
Online decisions are geometric proposals, not VLM or physical correctness claims.
"""
import base64
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from agent.placement_agent import StepGate
from perception.instance_correspondence import correspond, identify_addition, match_corresponding_receivers
from perception.reference_contacts import projected_receivers, filter_cells
from perception.video_reference_selection import quality
from perception.stud_geometry import detect_studs
from perception.contact_cells import enumerate_cells

TTL = .8


def load_protocol(root, mode=None):
    manifest = json.loads((Path(root)/'protocol.json').read_text(encoding='utf-8'))
    if manifest.get('schema') == 'camera-recipe-v1':
        from agent.camera_recipe import CameraRecipeProtocol
        return CameraRecipeProtocol(root,mode=mode)
    if mode is not None and mode!=manifest.get('mode','assemble'):
        raise ValueError('Mode override requires a reversible recipe')
    mode = manifest.get('mode', 'assemble')
    if mode == 'assemble':
        return Protocol(root)
    if mode == 'remove':
        from agent.lego_removal import RemovalProtocol
        return RemovalProtocol(root)
    raise ValueError('Unsupported protocol mode')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode_image(encoded):
    raw = base64.b64decode(encoded, validate=True)
    # Pillow checks dimensions before OpenCV allocates a decoded frame.
    from PIL import Image
    import io
    with Image.open(io.BytesIO(raw)) as im:
        if im.format not in ('JPEG', 'PNG') or min(im.size) < 32 or max(im.size) > 640:
            raise ValueError('Expected JPEG/PNG with sides between 32 and 640')
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Invalid image')
    return image, hashlib.sha256(raw).hexdigest()


def unpack_group(group, shape):
    dims = group.get('maskShape')
    if (group.get('maskEncoding') != 'numpy-packbits-big' or not isinstance(dims, list)
            or len(dims) != 3 or any(type(v) is not int for v in dims)
            or not 0 <= dims[0] <= 12 or dims[1:] != list(shape[:2])):
        raise ValueError('Invalid SAM mask dimensions/encoding')
    count = math.prod(dims)
    raw = base64.b64decode(group['masksBase64'], validate=True)
    if len(raw) != (count + 7) // 8:
        raise ValueError('Invalid SAM mask payload length')
    return np.unpackbits(np.frombuffer(raw, np.uint8))[:count].reshape(dims).astype(bool)


class Protocol:
    mode = 'assemble'
    def __init__(self, root):
        root = Path(root)
        self.manifest = json.loads((root/'protocol.json').read_text())
        self.id = digest(root/'protocol.json')
        for name, sha in self.manifest['files'].items():
            path = (root/name).resolve()
            if path.parent != root.resolve() or digest(path) != sha:
                raise ValueError('Protocol evidence changed')
        self.images = [cv2.imread(str(root/f'reference-{i}.jpg')) for i in range(4)]
        self.masks = [np.load(root/f'reference-{i}.npz', allow_pickle=False)['masks'] for i in range(4)]
        for image, masks in zip(self.images, self.masks):
            if image is None or masks.ndim != 3 or masks.shape[1:] != image.shape[:2] or masks.dtype != bool:
                raise ValueError('Invalid frozen reference')
        self.transitions = []
        for i in range(3):
            added = identify_addition(self.images[i], self.masks[i], self.images[i+1], self.masks[i+1], 'correspondence')
            support = projected_receivers(self.masks[i+1], added['instance']) if added['valid'] else {'valid': False}
            self.transitions.append(dict(added=added, support=support))

    def analyze(self, image, masks, hands):
        q = quality(image, list(masks), list(hands))
        if not q['eligible']:
            return dict(state=-1, visibility='occluded', reason='hand_or_missing_assembly', quality=q)
        candidates = []
        for i in range(4):
            match = correspond(self.images[i], self.masks[i], image, masks, addition=False)
            if match['valid']:
                candidates.append(dict(state=i, match=match))
        if len(candidates) != 1:
            return dict(state=-1, visibility='uncertain', reason='nonunique_state_correspondence', candidates=candidates, quality=q)
        return dict(state=candidates[0]['state'], visibility='clear', reason='unique_geometric_state',
                    correspondence=candidates[0]['match'], quality=q)

    def contact(self, state, image, masks):
        ref = self.transitions[state]
        if not ref['added']['valid'] or not ref['support']['valid']:
            return dict(allowed=False, reason='unresolved_reference_contact')
        ids = [r['instance'] for r in ref['support']['receivers']]
        match = match_corresponding_receivers(self.images[state], self.masks[state], image, masks, ref['added'], ids)
        if not match['valid']:
            return dict(allowed=False, reason='current_support_identity_failed', match=match)
        studs = detect_studs(image, masks)
        cells = enumerate_cells(studs, image.shape)
        if len(cells) > 12:
            return dict(allowed=False, reason='excessive_contact_candidates')
        filtered = filter_cells(cells, masks, [m['current'] for m in match['matches']])
        if not filtered['unique']:
            return dict(allowed=False, reason='nonunique_supported_cell', candidateFilter=filtered)
        cell = next(c for c in cells if c['id'] == filtered['cell'])
        return dict(allowed=True, reason='unique_reference_supported_cell', geometry=cell, match=match)


class LiveSession:
    def __init__(self, state_count=4, ttl_seconds=TTL):
        if not math.isfinite(ttl_seconds) or not 0 < ttl_seconds <= 2:
            raise ValueError('Freshness budget must be 0..2 seconds')
        self.ttl_seconds=ttl_seconds
        self.gate = StepGate(state_count=state_count)
        self.last_id = -1
        self.last_capture = -1.
        from agent.view_calibration import ViewCalibration
        self.view_calibration=ViewCalibration()
        from agent.rotation_guidance import CameraPlanBinding
        self.plan_binding=CameraPlanBinding()

    def reserve(self, frame_id, capture_seconds):
        if frame_id <= self.last_id or not math.isfinite(capture_seconds) or capture_seconds <= self.last_capture:
            raise ValueError('Duplicate or out-of-order frame')
        self.last_id, self.last_capture = frame_id, capture_seconds

    def would_confirm(self, analysis):
        state = analysis['state']
        allowed = state == 0 if self.gate.state is None else state in (self.gate.state,self.gate.state+1)
        return (analysis['visibility']=='clear' and type(state) is int and 0 <= state < self.gate.final_state and allowed and
                self.gate.candidate==state and self.gate.hits>=self.gate.required-1)

    def finish(self, frame_id, analysis, processing_seconds):
        if frame_id != self.last_id:
            raise ValueError('Superseded frame')
        fresh = 0 <= processing_seconds <= self.ttl_seconds
        observation = SimpleNamespace(state=analysis['state'], visibility=analysis['visibility'], target=[])
        result = self.gate.update(observation if fresh else None, frame_id)
        return dict(**result, eligible=fresh and result['reason'] == 'stable_visual_match' and
                    analysis['state'] == self.gate.state and self.gate.state < self.gate.final_state,
                    fresh=fresh, freshnessReason='fresh' if fresh else 'inference_expired')
