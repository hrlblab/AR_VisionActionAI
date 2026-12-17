"""Unity webcam API. Only reference protocols are loaded; no execution video is read."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import httpx
from fastapi import FastAPI
from agent.lego_live import load_protocol
from agent.camera_guidance import protocol_info
from lego_live_server import create_app as live_app

ROOT = Path(__file__).resolve().parent


def create_app(protocols=None, segment=None, enable_speech=False):
    if protocols is None:
        config = Path(os.getenv('LEGO_CAMERA_CONFIG', str(ROOT / 'lego_camera_protocols.json')))
        entries = json.loads(config.read_text(encoding='utf-8'))['protocols']
        protocols = {entry['key']: (entry['label'], load_protocol((config.parent / entry['path']).resolve(),mode=entry.get('mode')))
                     for entry in entries}
    if not protocols or any(not re.fullmatch('[a-z0-9_-]{1,40}', key) for key in protocols):
        raise ValueError('Nonempty registry with URL-safe protocol keys required')
    sam_url = os.getenv('LEGO_SAM_URL', 'http://127.0.0.1:8012').rstrip('/')
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
            app.state.sam_client = client
            yield
    app = FastAPI(title='VisionLanguageProtocol Camera Guidance', lifespan=lifespan)
    lock = asyncio.Lock()
    async def remote(payload):
        response = await app.state.sam_client.post(sam_url + '/segment', json=payload)
        response.raise_for_status()
        return response.json()
    @app.get('/health')
    async def health():
        try:
            response = await app.state.sam_client.get(sam_url + '/health', timeout=2)
            response.raise_for_status()
            sam = response.json()
        except (httpx.HTTPError, ValueError):
            sam = dict(status='unavailable')
        return dict(service='lego-camera-v1', status='ready' if segment or sam.get('status') == 'ready' else 'loading',
                    samStatus=sam.get('status'), source='unity_camera', videoReplay=False)
    @app.get('/protocols')
    async def catalog():
        return dict(protocols=[dict(key=key, label=label, **protocol_info(protocol))
                               for key, (label, protocol) in protocols.items()])
    for key, (_, protocol) in protocols.items():
        # Camera UI pairs every cue with its exact analyzed still, never a later
        # live image. Allow the observed webcam workload without extending replay TTLs.
        app.mount('/p/' + key, live_app(protocol, segment or remote, shared_lock=lock, ttl_seconds=1.5,
            diagnostic_capture_root=ROOT/'local_data/camera_diagnostics',camera_tracking=True))
    if enable_speech:
        import speech
        app.include_router(speech.router)
        app.state.speech_task = None
        @app.post('/speech/start')
        async def start_speech():
            if app.state.speech_task is None or app.state.speech_task.done() and speech.status['state'] == 'error':
                app.state.speech_task = asyncio.create_task(asyncio.to_thread(speech.warmup))
            return dict(speech.status)
    return app


def production_app():
    return create_app(enable_speech=True)
