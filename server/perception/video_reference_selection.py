"""Observable image-quality gates, not task-correctness or completion checks."""
import cv2
import numpy as np


def hand_proximity(object_mask, hand_mask):
    """Visible SAM masks can be disjoint even while a hand covers/grips a piece."""
    radius=max(3,round(np.sqrt(object_mask.sum())*.03))
    vicinity=cv2.dilate(object_mask.astype(np.uint8),np.ones((2*radius+1,2*radius+1),np.uint8)).astype(bool)
    overlap=float((vicinity&hand_mask).sum()/max(1,int(vicinity.sum())))
    return overlap,radius


def quality(image,objects,hands):
    if not objects:
        return dict(eligible=False,reason='no_assembly_mask',sharpness=0,handOverlap=None)
    assembly=np.any(objects,axis=0)
    if assembly.sum()<64:
        return dict(eligible=False,reason='assembly_too_small',sharpness=0,handOverlap=None)
    hand=np.any(hands,axis=0) if hands else np.zeros(assembly.shape,bool)
    overlap,radius=hand_proximity(assembly,hand)
    lap=cv2.Laplacian(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),cv2.CV_64F)
    sharpness=float(lap[assembly].var())
    eligible=overlap<=.01 and sharpness>0
    return dict(eligible=eligible,reason='hand_screened_visible' if eligible else 'hand_overlap_or_no_texture',
                handOverlap=overlap,sharpness=sharpness,assemblyArea=int(assembly.sum()),vicinityRadius=radius)


def select_frame(rows,interval,min_span=0):
    eligible={r['frame']:r for r in rows if r['quality']['eligible']}
    groups=[]
    for frame in sorted(eligible):
        if not groups or frame-groups[-1][-1]>interval: groups.append([])
        groups[-1].append(frame)
    repeated=[eligible[f] for group in groups if len(group)>=2 and group[-1]-group[0]>=min_span for f in group]
    return max(repeated,key=lambda r:(r['quality']['sharpness'],-r['frame'])) if repeated else None


def candidate_groups(plan):
    groups=[]
    states=plan['states']
    for index,state in enumerate(states):
        end=states[index+1]['frame'] if index+1<len(states) else float('inf')
        rows=[c for c in plan['calls'] if state['frame']<=c['frame']<end
              and c.get('parsed',{}).get('current_visibility')=='clear'
              and c.get('parsed',{}).get('relation')=='same']
        groups.append((state,rows))
    return groups
