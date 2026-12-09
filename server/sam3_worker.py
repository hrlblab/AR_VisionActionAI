"""Loopback-only SAM 3 GPU worker using the dedicated environment and stdlib HTTP."""
import argparse
import base64
import hashlib
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
from perception.sam3 import Sam3Segmenter

MAX_BODY = 2_100_000


def mask_box(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError('Empty mask')
    h, w = mask.shape
    return [float(x.min())/w*1000, float(y.min())/h*1000,
            float(x.max()+1)/w*1000, float(y.max()+1)/h*1000]


def decode_request(payload):
    if not isinstance(payload, dict):
        raise ValueError('Expected an object')
    prompts = payload.get('prompts')
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= 2:
        raise ValueError('Expected one or two concept prompts')
    if any(not isinstance(p, str) or not p.strip() or len(p) > 60 for p in prompts):
        raise ValueError('Invalid concept prompt')
    encoded = payload.get('imageBase64')
    if not isinstance(encoded, str) or len(encoded) > 2_000_000:
        raise ValueError('Image size invalid')
    raw = base64.b64decode(encoded, validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        if image.format not in ('JPEG', 'PNG') or image.width*image.height > 4_000_000:
            raise ValueError('Image dimensions or format invalid')
        image = image.convert('RGB')
    return image, prompts, hashlib.sha256(raw).hexdigest()


class Worker:
    def __init__(self, model_path, precision, threshold=.5, retain_cuda_cache=False):
        self.model = None
        self.lock = threading.Lock()
        self.state = {'status': 'loading', 'model': 'SAM 3', 'device': 'cuda', 'precision': precision,
                      'boxSource': 'mask_extent', 'threshold': threshold, 'maskThreshold': .5,
                      'retainCudaAllocatorCache': retain_cuda_cache}
        self.retain_cuda_cache = retain_cuda_cache
        self.threshold = threshold
        self.model_path, self.precision = model_path, precision

    def load(self):
        try:
            self.model = Sam3Segmenter(self.model_path, precision=self.precision, threshold=self.threshold)
            warmup = self.model.segment(Image.new('RGB', (64, 64)), 'object')
            if not self.retain_cuda_cache:
                self.model.torch.cuda.empty_cache()
            self.state.update(status='ready', loadMs=round(self.model.load_ms), warmupMs=round(warmup.latency_ms))
        except Exception as exc:
            self.state.update(status='error', error=f'{type(exc).__name__}: {exc}')

    def segment(self, payload):
        image, prompts, digest = decode_request(payload)
        include_masks = payload.get('includeMasks', False)
        if not isinstance(include_masks, bool):
            raise ValueError('includeMasks must be boolean')
        if include_masks and max(image.size) > 640:
            raise ValueError('Dense-mask responses require images up to 640 pixels per side')
        start = time.perf_counter()
        groups = []
        torch = self.model.torch
        torch.cuda.reset_peak_memory_stats()
        try:
            results = (self.model.segment_many(image, prompts) if include_masks else
                       [self.model.segment(image, prompt) for prompt in prompts])
            for prompt, result in zip(prompts, results):
                candidates = []
                for instance, mask in zip(result.instances, result.masks):
                    candidates.append({'bbox_1000': mask_box(mask), 'score': instance['score'],
                                       'mask_area_pixels': int(mask.sum()), 'instance_id': instance['instance_id']})
                candidates.sort(key=lambda x: x['score'], reverse=True)
                group = {'prompt': prompt, 'instances': candidates[:6], 'latencyMs': result.latency_ms}
                if include_masks:
                    if len(result.masks) > 12:
                        raise ValueError('Too many masks for bounded online geometry')
                    masks = np.asarray(result.masks, dtype=bool).reshape(-1, image.height, image.width)
                    group['maskEncoding'] = 'numpy-packbits-big'
                    group['maskShape'] = list(masks.shape)
                    group['masksBase64'] = base64.b64encode(np.packbits(masks.reshape(-1)).tobytes()).decode()
                groups.append(group)
            return {'sourceSha256': digest, 'frameId': payload.get('frameId'), 'groups': groups,
                    'provenance': 'sam3_estimate', 'boxSource': 'mask_extent',
                    'width': image.width, 'height': image.height, 'precision': self.precision,
                    'sharedImageEmbedding': include_masks,
                    'peakAllocatedMiB': round(torch.cuda.max_memory_allocated()/2**20),
                    'latencyMs': round((time.perf_counter()-start)*1000)}
        finally:
            # Only allocator storage is retained; segment_many computes a new
            # image embedding and fresh masks for every incoming image.
            if not self.retain_cuda_cache:
                torch.cuda.empty_cache()


def handler_for(worker):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, value):
            data = json.dumps(value).encode()
            try:
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError as exc:
                # Delivery failure is not an inference failure; never send a second response.
                self.close_connection = True
                self.log_message('response_delivery_failed code=%s error=%s', code, type(exc).__name__)

        def do_GET(self):
            if self.path != '/health':
                return self.reply(404, {'detail': 'Not found'})
            self.reply(200, dict(worker.state, busy=worker.lock.locked()))

        def do_POST(self):
            if self.path != '/segment':
                return self.reply(404, {'detail': 'Not found'})
            if worker.state['status'] != 'ready':
                return self.reply(503, {'detail': 'SAM 3 not ready', 'status': worker.state['status']})
            if not worker.lock.acquire(blocking=False):
                return self.reply(503, {'detail': 'SAM 3 busy; retry with a fresh frame'})
            try:
                self.connection.settimeout(10)
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_BODY:
                    return self.reply(413, {'detail': 'Invalid request size'})
                result = worker.segment(json.loads(self.rfile.read(length)))
                self.reply(200, result)
            except (ValueError, OSError) as exc:
                self.reply(400, {'detail': str(exc)})
            except Exception as exc:
                worker.state['lastError'] = f'{type(exc).__name__}: {exc}'
                self.reply(503, {'detail': worker.state['lastError']})
            finally:
                worker.lock.release()
    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8002)
    parser.add_argument('--precision', choices=['float32', 'bfloat16'], default='bfloat16')
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--retain-cuda-cache', action='store_true')
    parser.add_argument('--model', type=Path, default=Path(__file__).parent/'local_data/models/sam3')
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error('threshold must be between zero and one')
    worker = Worker(args.model, args.precision, args.threshold, args.retain_cuda_cache)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(worker))
    threading.Thread(target=worker.load, daemon=True).start()
    print(f'SAM 3 listening on 127.0.0.1:{args.port}; CUDA {args.precision}; no fallback', flush=True)
    server.serve_forever()
