import base64
import hashlib
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient
from lego_live_server import create_app


class Protocol:
    id='calibration-test';mode='assemble';state_count=2;supports_view_calibration=True
    manifest=dict(instructions=['Install test part.'])
    def analyze_with_contact(self,image,masks,hands,*,surface_overrides=None):
        cell=dict(id=3,polygon=[[8,8],[48,8],[48,48],[8,48]],centers=[[18,18],[38,18],[38,38],[18,38]])
        analysis=dict(state=0,visibility='clear',reason='test')
        if not surface_overrides:
            analysis['viewCalibration']=dict(targetId='part',state=0,receiverInstances={'receiver':0},candidates=[cell])
            return analysis,dict(allowed=False,reason='placement_view_confirmation_required')
        return analysis,dict(allowed=True,purpose='proposal',reason='current_stud_surface_target',geometry=dict(
            polygon=cell['polygon'],studCenters=cell['centers'],kind='propose_place',projectionType='observed_stud_contact'))


class CalibrationApiTests(unittest.TestCase):
    def test_explicit_selection_requires_fresh_repeat_and_is_not_global(self):
        raw=cv2.imencode('.jpg',np.zeros((64,64,3),np.uint8))[1].tobytes();sha=hashlib.sha256(raw).hexdigest()
        async def segment(payload):
            return dict(frameId=payload['frameId'],sourceSha256=sha,provenance='sam3_estimate',groups=[
                dict(prompt=p,maskShape=[0,64,64],maskEncoding='numpy-packbits-big',masksBase64='') for p in payload['prompts']])
        with TestClient(create_app(Protocol(),segment,ttl_seconds=1.5)) as client:
            sid=client.post('/sessions').json()['sessionId']
            def frame(i,session=sid):
                return client.post(f'/sessions/{session}/frames',json=dict(frameId=i,captureSeconds=i+1,imageBase64=base64.b64encode(raw).decode())).json()
            first=frame(0);self.assertIsNone(first['calibration'])
            second=frame(1);self.assertFalse(second['guidance']['visible']);token=second['calibration']['token']
            self.assertEqual(client.post(f'/sessions/{sid}/calibration',json=dict(token=token,candidateId=4)).status_code,409)
            choice=client.post(f'/sessions/{sid}/calibration',json=dict(token=token,candidateId=3))
            self.assertTrue(choice.json()['requiresFreshObservation'])
            self.assertFalse(frame(2)['guidance']['visible'])
            self.assertTrue(frame(3)['guidance']['visible'])
            other=client.post('/sessions').json()['sessionId'];frame(0,other)
            self.assertIsNotNone(frame(1,other)['calibration'])
            self.assertEqual(client.post(f'/sessions/{other}/calibration',json=dict(token=token,candidateId=3)).status_code,409)
            old=frame(2,other)['calibration']['token'];frame(3,other)
            self.assertEqual(client.post(f'/sessions/{other}/calibration',json=dict(token=old,candidateId=3)).status_code,409)


if __name__=='__main__':unittest.main()
