"""Short-lived same-camera tracking of admitted cues, never a task-state observer."""
import copy
import time
import cv2
import numpy as np
from perception.placement_tracking import tracker_for_indicator,project,polygon_mask
from perception.stud_geometry import detect_studs,contact_geometry


class CameraCueTracker:
    def __init__(self,ttl):
        self.max_age=min(ttl,1.25)
        self.clear()

    def clear(self):
        self.tracker=None

    def seed(self,image,result,started):
        self.clear()
        geometry=result.get('indicator')
        if (not geometry or not result.get('guidance',{}).get('visible')
                or not result.get('gate',{}).get('eligible') or result.get('error')):return
        if geometry.get('kind') not in ('propose_place','propose_remove','remove_object','contact_surface'):return
        if time.monotonic()-started>=self.max_age:return
        tracker=tracker_for_indicator(image,geometry)
        if tracker.features is None or len(tracker.features)<10:return
        self.tracker=tracker
        self.contact=copy.deepcopy(result['contact'])
        self.started=started;self.capture=result['captureSeconds']
        self.frame_id=result['sourceFrameId'];self.state=result['state']

    def follow(self,image,capture,state,now=None):
        if self.tracker is None:return None
        injected_clock=now is not None
        now=time.monotonic() if now is None else now
        age=max(now-self.started,capture-self.capture)
        if state!=self.state or capture<=self.capture or not 0<=age<self.max_age:
            self.clear();return None
        registration=self.tracker.register(image)
        if not registration.visible:
            self.clear();return None
        contact=copy.deepcopy(self.contact);geometry=contact['geometry']
        geometry['polygon']=project(geometry['polygon'],registration.matrix).tolist()
        if geometry.get('projectionType')=='observed_stud_contact':
            expected=project(geometry['studCenters'],registration.matrix)
            # Re-detect current rims. Optical flow alone never fabricates studs.
            mask=polygon_mask(image.shape,geometry['polygon'])>0
            studs=detect_studs(image,np.array([mask]),multi_contrast=True,
                               **({'color_contrast':True} if geometry.get('fullPartFootprint') else {}))
            if len(studs)<4:self.clear();return None
            centers=np.float32([s['center'] for s in studs])
            distances=np.linalg.norm(expected[:,None]-centers[None,:],axis=2)
            nearest=distances.argmin(axis=1)
            pitch=min(np.linalg.norm(a-b) for i,a in enumerate(expected) for b in expected[i+1:])
            if len(set(nearest))!=4 or distances[np.arange(4),nearest].max()>max(2.5,.18*pitch):
                self.clear();return None
            cell=contact_geometry(studs,[studs[i]['id'] for i in nearest],image.shape)
            if not cell['valid']:self.clear();return None
            geometry.update(studCenters=cell['centers'])
            if not geometry.get('fullPartFootprint'):geometry['polygon']=cell['polygon']
        # Account for CPU work too; never restart the semantic deadline on a track.
        age=max(age,time.monotonic()-self.started) if not injected_clock else age
        remaining=self.max_age-age
        if remaining<=.05:self.clear();return None
        contact['reason']='camera_local_2d_tracking'
        return dict(contact=contact,semanticFrameId=self.frame_id,semanticAgeMs=age*1000,
                    ttlSeconds=min(.3,remaining),registration=registration.metrics())
