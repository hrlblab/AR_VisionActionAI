import asyncio
import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
import threading
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient
from lego_camera_server import create_app
from agent.camera_guidance import attach_guidance, detection_guidance
from agent.lego_live import LiveSession


class Protocol:
    id = 'reference-a'
    mode = 'assemble'
    state_count = 3
    manifest = dict(instructions=['Place the next block.', 'Place the final block.'], scope='Test reference only')
    def analyze(self, image, masks, hands):
        return dict(state=0, visibility='clear', reason='test_visual_match')
    def contact(self, *args):
        return dict(allowed=True, geometry=dict(polygon=[[5,5],[30,5],[30,30],[5,30]]))


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.raw = cv2.imencode('.jpg', np.zeros((64,64,3), np.uint8))[1].tobytes()
        self.sha = hashlib.sha256(self.raw).hexdigest()
        self.calls = []
    async def segment(self, payload):
        self.calls.append(payload)
        return dict(sourceSha256=self.sha, frameId=payload['frameId'], provenance='sam3_estimate',
                    groups=[dict(prompt=p, maskShape=[0,64,64], maskEncoding='numpy-packbits-big', masksBase64='')
                            for p in payload['prompts']])
    def payload(self, frame):
        return dict(frameId=frame, captureSeconds=float(frame+1), imageBase64=base64.b64encode(self.raw).decode())
    def app(self, segment=None):
        return create_app({'first': ('First', Protocol()), 'second': ('Second', Protocol())}, segment or self.segment)
    def test_catalog_session_and_real_uploaded_bytes(self):
        with TestClient(self.app()) as client:
            catalog = client.get('/protocols').json()['protocols']
            self.assertEqual(catalog[0]['stateCount'], 3)
            self.assertEqual(catalog[0]['instructions'], Protocol.manifest['instructions'])
            sid = client.post('/p/first/sessions').json()['sessionId']
            self.assertEqual(client.get('/p/first/protocol').json()['protocolId'], Protocol.id)
            for frame in range(2):
                result = client.post(f'/p/first/sessions/{sid}/frames', json=self.payload(frame)).json()
            packet = result['guidance']
            self.assertTrue(packet['visible'])
            self.assertEqual(packet['imageSha256'], self.sha)
            self.assertEqual(packet['streamId'], sid)
            self.assertEqual(packet['polygon'][0], dict(x=5/64, y=5/64))
            self.assertEqual(packet['instruction'], 'Place the next block.')
            self.assertFalse(packet['canAdvanceStep'])
            self.assertFalse(packet['physicalCompletion'])
            self.assertEqual(base64.b64decode(self.calls[-1]['imageBase64']), self.raw)
            self.assertEqual(client.post(f'/p/second/sessions/{sid}/frames', json=self.payload(2)).status_code, 404)
            client.delete(f'/p/first/sessions/{sid}')
            self.assertEqual(client.post(f'/p/first/sessions/{sid}/frames', json=self.payload(2)).status_code, 404)
    def test_wrong_evidence_has_no_geometry(self):
        async def wrong(payload):
            result = await self.segment(payload); result['sourceSha256'] = 'wrong'; return result
        with TestClient(self.app(wrong)) as client:
            sid = client.post('/p/first/sessions').json()['sessionId']
            reply = client.post(f'/p/first/sessions/{sid}/frames', json=self.payload(0)).json()
            self.assertFalse(reply['guidance']['visible'])
            self.assertIn('mismatch', reply['error'])
    def test_expired_or_unadmitted_geometry_cannot_be_upgraded(self):
        for gate in (dict(eligible=False, fresh=False), dict(eligible=False, fresh=True)):
            result = dict(sessionId='live', sourceFrameId=1, sourceSha256='hash', width=64, height=64,
                          state=0, indicator=dict(polygon=[[1,1],[9,1],[9,9]]), contact=dict(allowed=True), gate=gate)
            self.assertFalse(attach_guidance(result, Protocol())['guidance']['visible'])
    def test_shared_gpu_lock_rejects_parallel_protocol_calls(self):
        started = threading.Event()
        async def slow(payload):
            started.set(); await asyncio.sleep(.3); return await self.segment(payload)
        with TestClient(self.app(slow)) as client, ThreadPoolExecutor(1) as pool:
            first = client.post('/p/first/sessions').json()['sessionId']
            second = client.post('/p/second/sessions').json()['sessionId']
            job = pool.submit(client.post, f'/p/first/sessions/{first}/frames', json=self.payload(0))
            self.assertTrue(started.wait(2))
            self.assertEqual(client.post(f'/p/second/sessions/{second}/frames', json=self.payload(0)).status_code, 429)
            self.assertEqual(job.result().status_code, 200)
    def test_configuration_loads_existing_reference_protocols(self):
        app = create_app()
        with TestClient(app) as client:
            protocols = client.get('/protocols').json()['protocols']
            self.assertEqual({p['mode'] for p in protocols}, {'assemble','remove'})
            self.assertTrue(all(p['instructions'] for p in protocols))

    def test_camera_budget_accepts_860ms_but_still_rejects_expiry(self):
        session=LiveSession(ttl_seconds=1.5)
        for frame in range(2):
            session.reserve(frame,float(frame+1))
            result=session.finish(frame,dict(state=0,visibility='clear'),.86)
        self.assertTrue(result['eligible'])
        session.reserve(2,3.)
        self.assertFalse(session.finish(2,dict(state=1,visibility='clear'),1.6)['eligible'])
        self.assertEqual(session.gate.state,0)
        for budget in (0,3,float('nan'),float('inf')):
            with self.assertRaises(ValueError):LiveSession(ttl_seconds=budget)

    def test_detection_packets_are_only_frame_bound_inspection(self):
        masks=np.zeros((2,64,64),bool);masks[0,10:30,10:30]=True
        packets=detection_guidance(masks,'s','p',7,'hash',64,64)
        self.assertEqual(len(packets),1)
        packet=packets[0]
        self.assertEqual((packet['streamId'],packet['protocolId'],packet['frameId'],packet['imageSha256']),('s','p',7,'hash'))
        self.assertEqual(packet['purpose'],'inspection')
        self.assertTrue(packet['visible']);self.assertFalse(packet['canAdvanceStep'])
        self.assertFalse(packet['taskTargetVerified']);self.assertFalse(packet['physicalCompletion'])

    def test_unknown_step_returns_masks_without_inventing_task_target(self):
        class Unknown(Protocol):
            def analyze(self,*args):return dict(state=-1,visibility='uncertain',reason='no_unique_projected_stage')
        async def segmented(payload):
            r=await self.segment(payload)
            mask=np.zeros((1,64,64),bool);mask[0,10:30,10:30]=True
            r['groups'][0].update(maskShape=[1,64,64],masksBase64=base64.b64encode(np.packbits(mask)).decode())
            return r
        with TestClient(create_app({'test':('Unknown',Unknown())},segmented)) as client:
            sid=client.post('/p/test/sessions').json()['sessionId']
            result=client.post(f'/p/test/sessions/{sid}/frames',json=self.payload(0)).json()
            self.assertFalse(result['guidance']['visible'])
            self.assertEqual(result['rawCandidateCount'],1)
            self.assertEqual(len(result['detections']),1)
            self.assertEqual(result['ttlSeconds'],1.5)
            self.assertIsNone(result['state'])
            diagnostic=client.get('/p/test/diagnostics').json()
            self.assertEqual(diagnostic['last']['sessionId'],sid)
            self.assertEqual(diagnostic['recent'][0]['rawCandidateCount'],1)


if __name__ == '__main__': unittest.main()
