"""Session-only user selection of frame-bound candidate cells. No task authority."""
import copy
import time
import uuid
from agent.lego_removal import clean_removal_proposals


class ViewCalibration:
    def __init__(self):
        self.pending=None
        self.overrides={}

    def offer(self,analysis,image,masks,frame,sha,protocol,now=None):
        self.pending=None
        info=analysis.get('viewCalibration')
        if not info or not 1<=len(info['candidates'])<=8:return None
        now=time.monotonic() if now is None else now
        clean,_=clean_removal_proposals(image,masks)
        token=uuid.uuid4().hex
        self.pending=dict(token=token,info=copy.deepcopy(info),image=image.copy(),masks=clean.copy(),
            frame=frame,sha=sha,protocol=protocol,deadline=now+45)
        h,w=image.shape[:2]
        def points(values):return [dict(x=float(x)/w,y=float(y)/h) for x,y in values]
        return dict(token=token,frameId=frame,imageSha256=sha,protocolId=protocol,targetId=info['targetId'],
            expiresInSeconds=45,requiresExplicitSelection=True,
            choices=[dict(id=c['id'],label=f"Region {i+1} / confirm orientation",polygon=points(c['polygon']),
                studCenters=points(c['centers'])) for i,c in enumerate(info['candidates'])])

    def choose(self,token,candidate,frame,protocol,state,now=None):
        now=time.monotonic() if now is None else now
        p=self.pending
        if (not p or p['token']!=token or p['frame']!=frame or p['protocol']!=protocol
                or p['deadline']<=now or p['info']['state']!=state):
            raise ValueError('Calibration snapshot expired or changed; request a new view')
        cell=next((c for c in p['info']['candidates'] if c['id']==candidate),None)
        if cell is None:raise ValueError('Unknown calibration candidate')
        key=p['info']['targetId']
        self.overrides[key]=(p['image'],p['masks'],dict(cell=copy.deepcopy(cell),receiverInstances=p['info']['receiverInstances']))
        self.pending=None
        return dict(accepted=True,targetId=key,requiresFreshObservation=True,completionAllowed=False)
