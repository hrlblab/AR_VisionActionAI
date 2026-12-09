"""Offline ASR with bounded rolling hypotheses and silence-finalized commands."""
import asyncio
import base64
from collections import deque
from contextlib import suppress
import os
from pathlib import Path
import threading
import time

import numpy as np
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from speech_commands import CommandGate, command_for
from speech_controls import quick_control

load_dotenv(Path(__file__).with_name(".env"))
_dll_handles = []
for directory in os.getenv("ASR_CUDA_PATHS", "").split(os.pathsep):
    if directory and Path(directory).is_dir():
        os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")
        if os.name == "nt":
            _dll_handles.append(os.add_dll_directory(directory))

router = APIRouter(prefix="/speech")
_lock = threading.Lock()
_model = None
_slots = asyncio.Semaphore(1)
_connections = set()
status = {"state": "loading", "model": os.getenv("ASR_MODEL", "large-v3"),
          "device": os.getenv("ASR_DEVICE", "cuda"), "error": ""}


def configured_language():
    language = os.getenv("ASR_LANGUAGE", "auto").strip().lower()
    return None if language in ("", "auto") else language


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(status["model"], device=status["device"],
                              compute_type="int8" if status["device"] == "cpu" else "float16",
                              local_files_only=True)
    return _model


def recognize(samples):
    with _lock:
        start = time.perf_counter()
        segments, info = get_model().transcribe(
            samples, language=configured_language(), task="transcribe",
            vad_filter=False, beam_size=1, temperature=0,
            condition_on_previous_text=False, max_new_tokens=96,
        )
        text = " ".join(s.text.strip() for s in segments
                        if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0).strip()
        return {"text": text, "language": info.language,
                "inferenceMs": round((time.perf_counter() - start) * 1000)}


def warmup():
    try:
        from faster_whisper.vad import get_vad_model
        get_vad_model()(np.zeros(8192, np.float32))
        recognize(np.zeros(16000, np.float32))
        status.update(state="ready", error="")
    except Exception as exc:
        status.update(state="error", error=str(exc))


@router.get("/status")
def speech_status():
    return dict(status, languageMode=configured_language() or "auto")


class AudioRequest(BaseModel):
    pcm: str = Field(max_length=5200000)
    sampleRate: int = Field(default=16000, ge=8000, le=48000)


@router.post("/transcribe")
def transcribe(request: AudioRequest):
    try:
        samples = np.frombuffer(base64.b64decode(request.pcm, validate=True), dtype="<i2").astype(np.float32) / 32768
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, "Invalid PCM16 audio") from exc
    duration = len(samples) / request.sampleRate
    if not 0.25 <= duration <= 21:
        raise HTTPException(400, "Record between 0.25 and 20 seconds")
    if np.sqrt(np.mean(samples ** 2)) < 0.001:
        return {"text": "", "language": "", "status": "no_speech"}
    if status["state"] != "ready":
        raise HTTPException(503, status["error"] or "ASR loading")
    if request.sampleRate != 16000:
        samples = np.interp(np.arange(int(duration * 16000)) * request.sampleRate / 16000,
                            np.arange(len(samples)), samples).astype(np.float32)
    result = recognize(samples)
    return dict(result, status="ok" if result["text"] else "no_speech")


class UtteranceBuffer:
    """Keeps at most eight seconds; forced truncations cannot execute commands."""
    def __init__(self):
        self.audio = np.empty(0, np.float32)
        self.preroll = np.empty(0, np.float32)
        self.silence = 0
        self.voiced = 0
        self.utterance_id = 1
        self.last_partial = 0
        self.discarding = False

    def push(self, samples, voiced):
        if self.discarding:
            self.silence = 0 if voiced else self.silence + len(samples)
            if self.silence >= 10240:
                self.discarding = False
                self.silence = 0
            return None
        if not len(self.audio) and not voiced:
            self.preroll = np.concatenate((self.preroll, samples))[-4800:]
            return None
        if not len(self.audio):
            self.audio = self.preroll
            self.preroll = np.empty(0, np.float32)
        self.audio = np.concatenate((self.audio, samples))
        self.voiced += len(samples) if voiced else 0
        self.silence = 0 if voiced else self.silence + len(samples)
        if self.silence >= 10240 or len(self.audio) >= 128000:
            return self.finish(truncated=len(self.audio) >= 128000)
        if len(self.audio) - self.last_partial >= 12800 and self.voiced >= 6400:
            self.last_partial = len(self.audio)
            return (self.utterance_id, self.audio.copy(), False, False, time.perf_counter())
        return None

    def finish(self, truncated=False):
        event = None
        if self.voiced >= 4000:
            event = (self.utterance_id, self.audio.copy(), True, truncated, time.perf_counter())
        self.audio = np.empty(0, np.float32)
        self.silence = self.voiced = self.last_partial = 0
        self.utterance_id += 1
        self.discarding = truncated
        return event


@router.websocket("/stream")
async def stream(ws: WebSocket):
    # The dedicated LEGO bridge requires authentication for WebSockets as well
    # as HTTP. The existing general agent service keeps its current policy.
    token = getattr(ws.app.state, 'speech_token', None)
    if token and (ws.headers.get('origin') or ws.headers.get('x-lego-bridge') != token):
        await ws.close(code=1008)
        return
    await ws.accept()
    if status["state"] != "ready":
        await ws.send_json({"type": "error", "text": status["error"] or "ASR loading"})
        await ws.close(code=1013)
        return
    if _connections:
        await ws.send_json({"type": "error", "text": "Microphone session already active"})
        await ws.close(code=1013)
        return
    _connections.add(ws)
    finals = deque()
    partial = None
    finished_ids = set()
    wake = asyncio.Event()
    gate = CommandGate()
    buffer = UtteranceBuffer()
    tail = np.zeros(8192, np.float32)
    stopping = False

    def enqueue(event):
        nonlocal partial
        if event is None:
            return
        if event[2]:
            if len(finals) >= 4:
                raise ValueError("ASR overloaded; reconnect and use shorter phrases")
            finals.append(event)
            finished_ids.add(event[0])
            partial = None
        else:
            partial = event
        wake.set()

    async def worker():
        nonlocal partial
        while True:
            await wake.wait()
            event = finals.popleft() if finals else partial
            if event is partial:
                partial = None
            if not finals and partial is None:
                wake.clear()
            if event is None:
                if stopping:
                    return
                continue
            uid, samples, final, truncated, queued_at = event
            async with _slots:
                inference = asyncio.create_task(asyncio.to_thread(recognize, samples))
                try:
                    result = await asyncio.shield(inference)
                except asyncio.CancelledError:
                    # A cancelled socket cannot cancel GPU work; retain its slot until it exits.
                    await inference
                    raise
            if not final and uid in finished_ids:
                continue
            agent_text = gate.accept_text(result["text"]) if final and not truncated else ""
            command = command_for(agent_text) if agent_text else ""
            control = quick_control(agent_text) if agent_text else ""
            await ws.send_json(dict(result, type="final" if final else "partial",
                                    utteranceId=uid, command=command, truncated=truncated,
                                    agentText=agent_text, dispatch=bool(agent_text), control=control,
                                    latencyMs=round((time.perf_counter() - queued_at) * 1000)))
            if final:
                finished_ids.discard(uid)
            if stopping and not finals and partial is None:
                return

    task = asyncio.create_task(worker())
    receive_task = None
    try:
        from faster_whisper.vad import get_vad_model
        vad = get_vad_model()
        await ws.send_json(dict(type="ready", sampleRate=16000, **speech_status()))
        while not stopping:
            receive_task = asyncio.create_task(ws.receive())
            done, _ = await asyncio.wait((receive_task, task), return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                task.result()
                break
            msg = receive_task.result()
            if token:
                ws.app.state.last_request = time.monotonic()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text") == "stop":
                stopping = True
                enqueue(buffer.finish())
                wake.set()
                await task
                await ws.send_json({"type": "stopped"})
                await ws.close()
                break
            data = msg.get("bytes")
            if data is None or not 2 <= len(data) <= 6400 or len(data) % 2:
                raise ValueError("Send binary PCM16 LE mono, 16 kHz, chunks <= 200 ms")
            samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
            tail = np.concatenate((tail, samples))[-8192:]
            probability = float(np.max(vad(tail)[-5:]))
            enqueue(buffer.push(samples, probability >= 0.5))
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception as exc:
        with suppress(Exception):
            await ws.send_json({"type": "error", "text": str(exc)})
            await ws.close(code=1011)
    finally:
        for pending in (task, receive_task):
            if pending is not None:
                pending.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await pending
        _connections.discard(ws)
