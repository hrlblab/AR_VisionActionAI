import base64
import hashlib
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient
from lego_live_server import create_app
from agent.protocol_rotation import RotationPlan
from test_protocol_rotation import recipe_and_geometry


class Protocol:
    id='rotation-api';mode='assemble';state_count=4;supports_rotation_binding=True
    manifest=dict(instructions=['a','b','cap'])
    def __init__(self):
        recipe,data=recipe_and_geometry();self.rotation_plan=RotationPlan(data,recipe)
        self.fail=False;self.last=None
    def analyze_with_contact(self,image,masks,hands,*,plan_binding):
        self.last=plan_binding
        bound=plan_binding.protocol_id is not None
        if not bound:plan_binding.pending=(self.id,self.rotation_plan,2,{'all_steps':'test-only'})
        if self.fail:raise ValueError('deliberate test failure after pending')
        return (dict(state=0,visibility='clear',reason='test',alreadyBound=bound),
                dict(allowed=True,reason='rotation_bound_surface_target',purpose='proposal',geometry=dict(
                    kind='propose_place',projectionType='observed_stud_contact',
                    polygon=[[8,8],[48,8],[48,48],[8,48]],studCenters=[[18,18],[38,18],[38,38],[18,38]])))


class RotationBindingApiTests(unittest.TestCase):
    def test_fresh_repeat_commits_and_restart_isolated(self):
        raw=cv2.imencode('.jpg',np.zeros((64,64,3),np.uint8))[1].tobytes()
        async def segment(payload):
            return dict(frameId=payload['frameId'],sourceSha256=hashlib.sha256(raw).hexdigest(),provenance='sam3_estimate',groups=[
                dict(prompt=p,maskShape=[0,64,64],maskEncoding='numpy-packbits-big',masksBase64='') for p in payload['prompts']])
        p=Protocol()
        with TestClient(create_app(p,segment,ttl_seconds=1.5)) as client:
            sid=client.post('/sessions').json()['sessionId']
            def frame(i):
                return client.post(f'/sessions/{sid}/frames',json=dict(frameId=i,captureSeconds=i+1,imageBase64=base64.b64encode(raw).decode())).json()
            first=frame(0);self.assertFalse(first['guidance']['visible']);self.assertIsNone(p.last.pending)
            self.assertIsNone(p.last.orientation.binding)
            second=frame(1);self.assertTrue(second['guidance']['visible'])
            self.assertEqual(p.last.orientation.binding['turn'],2)
            self.assertTrue(frame(2)['analysis']['alreadyBound'])
            rejected=client.post(f'/sessions/{sid}/calibration',json=dict(token='cannot-rebind',candidateId=0))
            self.assertEqual(rejected.status_code,409)
            self.assertIn('locked',rejected.json()['detail'])
            client.delete(f'/sessions/{sid}');sid=client.post('/sessions').json()['sessionId']
            p.fail=True;self.assertIn('deliberate',frame(0)['error']);self.assertIsNone(p.last.pending)
            self.assertIsNone(p.last.orientation.binding)
            p.fail=False;self.assertFalse(frame(1)['analysis']['alreadyBound'])


if __name__=='__main__':unittest.main()
