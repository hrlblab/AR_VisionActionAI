import base64
import hashlib
import time
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from fastapi.testclient import TestClient
from lego_live_server import create_app
from perception.camera_cue_tracking import CameraCueTracker
from perception.placement_tracking import project
from agent.camera_guidance import protocol_info


def texture():
    gray=cv2.GaussianBlur(np.random.default_rng(381).integers(0,256,(240,320),dtype=np.uint8),(3,3),0)
    return cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)


def admitted(kind='propose_remove'):
    geometry=dict(kind=kind,polygon=[[40,40],[230,40],[230,190],[40,190]],regionLabel='Test target')
    if kind=='propose_place':
        geometry.update(projectionType='observed_stud_contact',studCenters=[[90,90],[130,90],[130,130],[90,130]])
    return dict(indicator=geometry,guidance=dict(visible=True),gate=dict(eligible=True),state=0,
        contact=dict(allowed=True,purpose='proposal',geometry=geometry),captureSeconds=10,sourceFrameId=3)


class CueTrackingTests(unittest.TestCase):
    def seed(self,kind='propose_remove'):
        image=texture();tracker=CameraCueTracker(1.5);start=time.monotonic()
        tracker.seed(image,admitted(kind),start)
        return image,tracker,start

    def test_camera_proposal_removal_tracks_object_not_background(self):
        image,tracker,start=self.seed()
        self.assertTrue(np.array_equal(tracker.tracker.anchor_mask,tracker.tracker.target_mask))
        matrix=np.float32([[1,0,5],[0,1,3]])
        frame=cv2.warpAffine(image,np.float32([[1,0,-10],[0,1,0]]),(320,240))
        mask=cv2.warpAffine(tracker.tracker.target_mask,matrix,(320,240))>0
        moved=cv2.warpAffine(image,matrix,(320,240));frame[mask]=moved[mask]
        result=tracker.follow(frame,10.2,0,now=start+.2)
        self.assertIsNotNone(result)
        expected=project(admitted()['indicator']['polygon'],matrix)
        self.assertLess(np.abs(np.asarray(result['contact']['geometry']['polygon'])-expected).max(),1)
        self.assertEqual(result['semanticFrameId'],3)

    def test_tracking_never_renews_semantics_and_checks_both_clocks(self):
        for capture,age in ((10.2,1.3),(11.3,.2)):
            image,tracker,start=self.seed()
            self.assertIsNone(tracker.follow(image,capture,0,now=start+age))
        image,tracker,start=self.seed()
        r=tracker.follow(image,11.1,0,now=start+1.1)
        self.assertIsNotNone(r);self.assertLessEqual(r['ttlSeconds'],.151)
        self.assertIsNone(tracker.follow(image,11.3,0,now=start+1.3))

    def test_failure_state_change_and_blank_immediately_clear(self):
        for mode in ('occlusion','state','shape'):
            image,tracker,start=self.seed()
            frame=np.zeros_like(image) if mode=='occlusion' else image[:80] if mode=='shape' else image
            self.assertIsNone(tracker.follow(frame,10.2,1 if mode=='state' else 0,now=start+.2))
            self.assertIsNone(tracker.follow(image,10.3,0,now=start+.3))

    def test_cannot_seed_unadmitted_geometry_or_reuse_for_another_session(self):
        image=texture();tracker=CameraCueTracker(1.5);result=admitted();result['gate']['eligible']=False
        tracker.seed(image,result,time.monotonic());self.assertIsNone(tracker.tracker)
        self.assertIsNone(CameraCueTracker(1.5).follow(image,10.2,0))

    def test_placement_requires_new_detected_rims_not_only_optical_flow(self):
        image,tracker,start=self.seed('propose_place')
        with patch('perception.camera_cue_tracking.detect_studs',return_value=[]):
            self.assertIsNone(tracker.follow(image,10.2,0,now=start+.2))
        image,tracker,start=self.seed('propose_place')
        studs=[dict(id=i,center=c,axes=[14,14],instance=0) for i,c in enumerate(admitted('propose_place')['indicator']['studCenters'])]
        with patch('perception.camera_cue_tracking.detect_studs',return_value=studs):
            result=tracker.follow(image,10.2,0,now=start+.2)
        self.assertIsNotNone(result);self.assertEqual(len(result['contact']['geometry']['studCenters']),4)


class CameraTrackingApiTests(unittest.TestCase):
    def test_current_frame_binding_no_state_advancement_and_sam_fallback(self):
        class Protocol:
            id='tracking-api';mode='remove';state_count=3
            manifest=dict(instructions=['Remove part','Remove next part'])
            def analyze_with_contact(self,image,masks,hands):
                return dict(state=0,visibility='clear',reason='fixture'),admitted()['contact']
        calls=[]
        async def segment(payload):
            calls.append(payload['frameId']);raw=base64.b64decode(payload['imageBase64'])
            return dict(frameId=payload['frameId'],sourceSha256=hashlib.sha256(raw).hexdigest(),provenance='sam3_estimate',
                groups=[dict(prompt=p,maskShape=[0,240,320],maskEncoding='numpy-packbits-big',masksBase64='') for p in payload['prompts']])
        with TestClient(create_app(Protocol(),segment,ttl_seconds=1.5,camera_tracking=True)) as client:
            sid=client.post('/sessions').json()['sessionId'];original=texture()
            def send(i,image,capture):
                raw=cv2.imencode('.jpg',image)[1].tobytes()
                return client.post(f'/sessions/{sid}/frames',json=dict(frameId=i,captureSeconds=capture,imageBase64=base64.b64encode(raw).decode()))
            self.assertFalse(send(0,original,10).json()['guidance']['visible'])
            self.assertTrue(send(1,original,10.1).json()['guidance']['visible'])
            moved=cv2.warpAffine(original,np.float32([[1,0,3],[0,1,2]]),(320,240))
            result=send(2,moved,10.2).json()
            self.assertTrue(result['trackingOnly']);self.assertEqual(calls,[0,1])
            self.assertEqual(result['state'],0);self.assertFalse(result['guidance']['canAdvanceStep'])
            self.assertEqual(result['guidance']['frameId'],2);self.assertEqual(result['semanticFrameId'],1)
            self.assertEqual(result['guidance']['imageSha256'],result['sourceSha256'])
            self.assertEqual(send(2,moved,10.3).status_code,400)
            self.assertFalse(send(3,original,12).json().get('trackingOnly',False));self.assertEqual(calls,[0,1,3])
            self.assertEqual(client.delete(f'/sessions/{sid}').status_code,200)
            self.assertEqual(send(4,original,12.1).status_code,404)

    def test_mode_pairing_binds_evidence_not_names(self):
        class Protocol:
            id='one';manifest=dict(files={'reference.jpg':'hash'},instructions=[])
        a=Protocol();b=Protocol();b.id='two';b.mode='remove'
        self.assertEqual(protocol_info(a)['familyId'],protocol_info(b)['familyId'])
        b.manifest=dict(files={'reference.jpg':'different'})
        self.assertNotEqual(protocol_info(a)['familyId'],protocol_info(b)['familyId'])


if __name__=='__main__':unittest.main()
