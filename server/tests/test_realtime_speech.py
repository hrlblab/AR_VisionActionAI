import unittest
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from speech_commands import CommandGate, command_for
import speech


class SpeechTests(unittest.TestCase):
    def test_auto_language_preserves_original_language(self):
        for value in ('auto', ' AUTO ', ''):
            model = Mock()
            model.transcribe.return_value = ([SimpleNamespace(text='Look at the camera.',
                no_speech_prob=0.01, avg_logprob=-0.1)], SimpleNamespace(language='en'))
            with patch.dict(os.environ, ASR_LANGUAGE=value), patch.object(speech, 'get_model', return_value=model):
                result = speech.recognize(np.zeros(16000, np.float32))
                self.assertIsNone(model.transcribe.call_args.kwargs['language'])
                self.assertEqual(model.transcribe.call_args.kwargs['task'], 'transcribe')
                self.assertEqual(result['language'], 'en')
                self.assertEqual(result['text'], 'Look at the camera.')
                self.assertEqual(speech.speech_status()['languageMode'], 'auto')

    def test_language_default_and_fixed_overrides(self):
        with patch.dict(os.environ):
            os.environ.pop('ASR_LANGUAGE', None)
            self.assertIsNone(speech.configured_language())
        for language in ('en', 'zh'):
            with patch.dict(os.environ, ASR_LANGUAGE=language):
                self.assertEqual(speech.configured_language(), language)
                self.assertEqual(speech.speech_status()['languageMode'], language)

    def test_commands_and_corrections(self):
        self.assertEqual(command_for("请开始手冲咖啡"), "start pour over")
        self.assertEqual(command_for("停止跟踪"), "stop tracking")
        self.assertEqual(command_for("开始手冲，不，先别开始"), "")
        self.assertEqual(command_for("不要停止跟踪"), "")
        self.assertEqual(command_for("Don't start pour over"), "")
        self.assertEqual(command_for("显示提示，然后显示目标框"), "")
        self.assertEqual(command_for("我已经放好滤纸了"), "report completion")

    def test_duplicate_window(self):
        gate = CommandGate()
        self.assertEqual(gate.accept("显示提示", 10), "show hint")
        self.assertEqual(gate.accept("显示提示", 11), "")
        self.assertEqual(gate.accept("显示提示", 13), "show hint")

    def test_endpointing_and_bound(self):
        buffer = speech.UtteranceBuffer()
        samples = np.ones(2560, np.float32)
        events = [buffer.push(samples, True) for _ in range(6)]
        self.assertTrue(any(e and not e[2] for e in events))
        for _ in range(4):
            event = buffer.push(samples * 0, False)
        self.assertTrue(event[2])
        self.assertFalse(event[3])
        self.assertEqual(len(buffer.audio), 0)
        results = [buffer.push(samples, True) for _ in range(55)]
        self.assertTrue(any(e and e[2] and e[3] for e in results))
        self.assertTrue(buffer.discarding)
        self.assertIsNone(buffer.push(samples, True))

    def test_silence_never_finalizes(self):
        buffer = speech.UtteranceBuffer()
        for _ in range(100):
            self.assertIsNone(buffer.push(np.zeros(2560, np.float32), False))
        self.assertIsNone(buffer.finish())
        self.assertLessEqual(len(buffer.preroll), 4800)

    def test_stream_partial_final_once(self):
        api = FastAPI()
        api.include_router(speech.router)
        # VAD input tail is voiced only when the latest chunk is voiced.
        vad = lambda x: np.array([float(x[-100:].max() > 0.1)])
        result = {"text": "显示目标框", "language": "zh", "inferenceMs": 1}
        with patch.dict(speech.status, state="ready"), patch("faster_whisper.vad.get_vad_model", return_value=vad), patch.object(speech, "recognize", return_value=result):
            with TestClient(api) as client, client.websocket_connect("/speech/stream") as ws:
                self.assertEqual(ws.receive_json()["type"], "ready")
                for _ in range(5):
                    ws.send_bytes(np.full(2560, 10000, dtype="<i2").tobytes())
                partial = ws.receive_json()
                self.assertEqual(partial["type"], "partial")
                self.assertEqual(partial["command"], "")
                for _ in range(4):
                    ws.send_bytes(bytes(5120))
                final = ws.receive_json()
                self.assertEqual(final["type"], "final")
                self.assertEqual(final["command"], "show target box")
                ws.send_text("stop")
                self.assertEqual(ws.receive_json()["type"], "stopped")

    def test_invalid_wire_format(self):
        api = FastAPI()
        api.include_router(speech.router)
        with patch.dict(speech.status, state="ready"), TestClient(api) as client:
            with client.websocket_connect("/speech/stream") as ws:
                self.assertEqual(ws.receive_json()["type"], "ready")
                ws.send_bytes(b"x")
                self.assertEqual(ws.receive_json()["type"], "error")

    def test_full_utterance_keeps_negations(self):
        gate = CommandGate()
        text = "不是咖啡机，是手冲，先别开始"
        self.assertEqual(gate.accept_text(text, 10), text)
        self.assertEqual(gate.accept_text(text, 11), "")
        self.assertEqual(gate.accept_text(text, 13), text)

    def test_english_question_is_not_dropped_by_command_router(self):
        text = 'Please tell me what you can see in the camera.'
        self.assertEqual(command_for(text), '')
        self.assertEqual(CommandGate().accept_text(text), text)


if __name__ == "__main__":
    unittest.main()
