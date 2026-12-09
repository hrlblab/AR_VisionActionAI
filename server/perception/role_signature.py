"""Conservative projected-neighborhood audit, not a physical connection detector."""
import cv2
import numpy as np

from perception.instance_correspondence import descriptors, _distance


def gap(a,b):
    distance=cv2.distanceTransform((~b).astype(np.uint8),cv2.DIST_L2,5)
    return float(distance[a].min()/max(4,np.sqrt(a.sum())))


def audit_role(reference_image,reference_masks,image,masks,reference_target,current_target,retained):
    reference,current=descriptors(reference_image,reference_masks),descriptors(image,masks)
    base=dict(valid=False,scope='projected_neighborhood_not_physical_connection',checks=[],identityVerified=False)
    if reference_target not in reference or current_target not in current:
        return dict(base,reason='missing_role_instance')
    appearance=float(_distance(reference[reference_target],current[current_target]))
    base['appearanceDistance']=appearance
    if appearance>1.25:return dict(base,reason='target_appearance_mismatch')
    lookalikes=[i for i,d in reference.items() if i!=reference_target and _distance(d,reference[reference_target])<1/3]
    base['referenceLookalikes']=lookalikes
    checks=[]
    for anchor in sorted(set(retained)-{reference_target}):
        if anchor not in reference:continue
        if any(_distance(reference[anchor],d)<1/3 for i,d in reference.items() if i!=anchor):continue
        values=sorted((float(_distance(reference[anchor],d)),i) for i,d in current.items() if i!=current_target)
        if not values or values[0][0]>1.25 or len(values)>1 and values[1][0]-values[0][0]<.25:continue
        distance,observed=values[0]
        # Mutual distinct appearance avoids assigning one observed anchor to
        # several different reference colors under illumination changes.
        alternatives=sorted((float(_distance(d,current[observed])),i) for i,d in reference.items())
        if alternatives[0][1]!=anchor or len(alternatives)>1 and alternatives[1][0]-alternatives[0][0]<.25:continue
        before=gap(reference_masks[reference_target],reference_masks[anchor])
        after=gap(masks[current_target],masks[observed])
        relation='near' if before<=.15 else 'far' if before>=.35 else 'unspecified'
        if relation=='unspecified':continue
        passed=after<=.25 if relation=='near' else after>=.12
        checks.append(dict(referenceAnchor=anchor,currentAnchor=observed,appearanceDistance=distance,
                           referenceGap=before,currentGap=after,relation=relation,passed=passed))
    base['checks']=checks
    if any(not c['passed'] for c in checks):return dict(base,reason='projected_role_conflict')
    if not any(c['relation']=='near' for c in checks):return dict(base,reason='no_visible_retained_neighbor')
    if lookalikes and len(checks)<2:return dict(base,reason='lookalike_role_underconstrained')
    return dict(base,valid=True,reason='compatible_projected_role')
