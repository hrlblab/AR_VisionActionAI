import base64
import hashlib
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock
import cv2
import numpy as np
from fastapi.testclient import TestClient
from agent.lego_live import Protocol, LiveSession, decode_image, unpack_group
from lego_live_server import create_app


class LiveGateTests(unittest.TestCase):
    def test_repeat_and_sequential_only(self):
        s = LiveSession()
        for frame,state,eligible in [(0,0,False),(1,0,True),(2,2,False),(3,1,False),(4,1,True)]:
            s.reserve(frame,frame+.1)
            self.assertEqual(s.finish(frame,dict(state=state,visibility='clear'),.2)['eligible'],eligible)
        self.assertEqual(s.gate.state,1)

    def test_expired_and_occluded_never_advance(self):
        s = LiveSession()
        for frame,visibility,latency in [(0,'clear',.1),(1,'clear',1.2),(2,'occluded',.1)]:
            s.reserve(frame,frame+.1)
            self.assertFalse(s.finish(frame,dict(state=0,visibility=visibility),latency)['eligible'])
        self.assertIsNone(s.gate.state)

    def test_duplicate_time_and_nonfinite_rejected(self):
        s = LiveSession(); s.reserve(1,1.)
        for frame,stamp in [(1,2.),(2,1.),(2,float('nan')),(2,float('inf'))]:
            with self.assertRaises(ValueError): s.reserve(frame,stamp)

    def test_final_is_never_an_indicator(self):
        s = LiveSession()
        for f in range(8):
            s.reserve(f,f+.1)
            result=s.finish(f,dict(state=f//2,visibility='clear'),.1)
        self.assertFalse(result['eligible'])
        self.assertFalse(result['completionAllowed'])
        self.assertEqual(s.gate.state,3)

    def test_geometry_is_scheduled_only_after_repeat_candidate(self):
        s=LiveSession(); a=dict(state=0,visibility='clear')
        self.assertFalse(s.would_confirm(a))
        s.reserve(0,0.); s.finish(0,a,.1)
        self.assertTrue(s.would_confirm(a))
        self.assertFalse(s.would_confirm(dict(state=2,visibility='clear')))
        self.assertFalse(s.would_confirm(dict(state=0,visibility='occluded')))


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.image=np.zeros((64,64,3),np.uint8)
        self.raw=cv2.imencode('.jpg',self.image)[1].tobytes()
        self.encoded=base64.b64encode(self.raw).decode()

    def test_mask_shape_and_payload_bound(self):
        group=dict(maskShape=[1,64,64],maskEncoding='numpy-packbits-big',masksBase64=base64.b64encode(bytes(512)).decode())
        self.assertEqual(unpack_group(group,self.image.shape).shape,(1,64,64))
        for bad in [dict(group,maskShape=[100000,64,64]),dict(group,maskShape=[1,64,65]),dict(group,masksBase64='')]:
            with self.assertRaises(ValueError): unpack_group(bad,self.image.shape)

    def test_api_uses_protocol_state_count_not_four(self):
        class FakeProtocol:
            id = 'synthetic-eight-states'
            state_count = 8
            state = 0
            def analyze(self, *args):
                return dict(state=self.state, visibility='clear')
            def contact(self, *args):
                return dict(allowed=True, geometry=dict(polygon=[[1,1],[5,1],[5,5],[1,5]]))
        protocol = FakeProtocol()
        async def segment(payload):
            return dict(sourceSha256=hashlib.sha256(self.raw).hexdigest(), frameId=payload['frameId'],
                        provenance='sam3_estimate', groups=[dict(prompt=p, maskShape=[0,64,64],
                            maskEncoding='numpy-packbits-big', masksBase64='') for p in payload['prompts']])
        with TestClient(create_app(protocol, segment)) as client:
            self.assertEqual(client.get('/health').json()['stateCount'], 8)
            reply = client.post('/sessions').json()
            self.assertEqual(reply['stateCount'], 8)
            for state in range(8):
                protocol.state = state
                for repeat in range(2):
                    frame = state*2+repeat
                    result = client.post(f'/sessions/{reply["sessionId"]}/frames', json=dict(
                        frameId=frame, captureSeconds=float(frame), imageBase64=self.encoded)).json()
                self.assertEqual(result['gate']['confirmedVisualState'], state)
                self.assertEqual(result['indicator'] is not None, state < 7)

    def test_decode_and_hash(self):
        image,sha=decode_image(self.encoded)
        self.assertEqual(image.shape,self.image.shape)
        self.assertEqual(sha,hashlib.sha256(self.raw).hexdigest())
        with self.assertRaises(ValueError): decode_image('bad!')

    def test_numpy_masks_pass_real_quality_boundary(self):
        protocol=Protocol.__new__(Protocol)
        empty=np.zeros((0,64,64),bool)
        result=protocol.analyze(self.image,empty,empty)
        self.assertEqual(result['state'],-1)
        self.assertEqual(result['quality']['reason'],'no_assembly_mask')
        masks=np.ones((1,64,64),bool)
        result=protocol.analyze(self.image,masks,masks)
        self.assertEqual(result['visibility'],'occluded')

    def test_api_freshness_binding_duplicate_and_stop(self):
        class FakeProtocol:
            id='test'
            def analyze(self,*args): return dict(state=0,visibility='clear')
            def contact(self,*args): return dict(allowed=True,geometry=dict(valid=True,polygon=[[1,1],[5,1],[5,5],[1,5]]))
        async def segment(payload):
            return dict(sourceSha256=hashlib.sha256(self.raw).hexdigest(),frameId=payload['frameId'],provenance='sam3_estimate',
                        groups=[dict(prompt=p,maskShape=[0,64,64],maskEncoding='numpy-packbits-big',masksBase64='') for p in payload['prompts']])
        with TestClient(create_app(FakeProtocol(),segment)) as client:
            sid=client.post('/sessions').json()['sessionId']
            path=f'/sessions/{sid}/frames'
            payload=dict(frameId=0,captureSeconds=0.,imageBase64=self.encoded)
            self.assertIsNone(client.post(path,json=payload).json()['indicator'])
            self.assertEqual(client.post(path,json=payload).status_code,400)
            payload.update(frameId=1,captureSeconds=.5)
            result=client.post(path,json=payload).json()
            self.assertIsNotNone(result['indicator'])
            self.assertFalse(result['completionAllowed'])
            self.assertFalse(result['onlineVlm'])
            client.delete(f'/sessions/{sid}')
            self.assertEqual(client.post(path,json=payload).status_code,404)

    def test_wrong_sam_source_fails_closed(self):
        class FakeProtocol: id='test'
        async def segment(payload): return dict(sourceSha256='wrong',frameId=0,groups=[])
        with TestClient(create_app(FakeProtocol(),segment)) as client:
            sid=client.post('/sessions').json()['sessionId']
            result=client.post(f'/sessions/{sid}/frames',json=dict(frameId=0,captureSeconds=0.,imageBase64=self.encoded)).json()
            self.assertIsNone(result['indicator'])
            self.assertIn('mismatch',result['error'])

    def test_busy_is_not_queued_and_stop_discards_late_result(self):
        started=threading.Event()
        class FakeProtocol:
            id='test'
            def analyze(self,*args): return dict(state=0,visibility='clear')
        async def segment(payload):
            started.set(); await asyncio.sleep(.3)
            return dict(sourceSha256=hashlib.sha256(self.raw).hexdigest(),frameId=0,provenance='sam3_estimate',
                        groups=[dict(prompt=p,maskShape=[0,64,64],maskEncoding='numpy-packbits-big',masksBase64='') for p in payload['prompts']])
        with TestClient(create_app(FakeProtocol(),segment)) as client, ThreadPoolExecutor(1) as pool:
            sid=client.post('/sessions').json()['sessionId']
            path=f'/sessions/{sid}/frames'
            payload=dict(frameId=0,captureSeconds=0.,imageBase64=self.encoded)
            pending=pool.submit(client.post,path,json=payload)
            self.assertTrue(started.wait(2))
            self.assertEqual(client.post(path,json=payload).status_code,429)
            client.delete(f'/sessions/{sid}')
            self.assertEqual(pending.result(timeout=3).status_code,409)

    def test_worker_dense_masks_use_shared_embedding_path(self):
        from sam3_worker import Worker
        from perception.sam3 import Segmentation
        worker=Worker('unused','bfloat16',.35)
        mask=np.ones((64,64),bool)
        prediction=Segmentation([dict(score=.9,instance_id=0)],[mask],10.)
        worker.model=SimpleNamespace(torch=MagicMock(),segment_many=MagicMock(return_value=[prediction,prediction]),
                                     segment=MagicMock(return_value=prediction))
        payload=dict(imageBase64=self.encoded,frameId=4,prompts=['toy building block','hand'],includeMasks=True)
        result=worker.segment(payload)
        self.assertTrue(result['sharedImageEmbedding'])
        self.assertEqual(worker.model.segment_many.call_count,1)
        worker.model.segment.assert_not_called()
        self.assertTrue(unpack_group(result['groups'][0],self.image.shape).all())
        payload.pop('includeMasks')
        result=worker.segment(payload)
        self.assertEqual(worker.model.segment.call_count,2)
        self.assertNotIn('maskShape',result['groups'][0])


if __name__=='__main__': unittest.main()
