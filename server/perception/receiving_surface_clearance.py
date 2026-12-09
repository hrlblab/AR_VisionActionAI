"""Visible unoccupied receiver faces support initial proposals, not joint proof."""
import cv2
import numpy as np
from perception.surface_lattice import _reference,fit_lattice
from perception.stud_geometry import detect_studs


def reference_topologies(recipe,surfaces):
    templates={}
    if not recipe.steps or not surfaces:return templates
    first=recipe.steps[0]
    surface=surfaces.get(first.targetId)
    if not surface:return templates
    image,masks,spec=surface
    for role,idx in spec['receiverInstances'].items():
        if role not in recipe.initialParts:continue
        _,grid=_reference(image.shape,image.tobytes(),masks[idx].astype(bool).tobytes())
        if grid['valid']:templates[role]=sorted([grid['cols'],grid['rows']])
    return templates


def observe_clearance(templates,image,masks,hands):
    result=dict(scope='visible_receiver_face_only',initialProposalOnly=True,
        physicalSeparationVerified=False,clearReceivers={},audits=[])
    if not templates:return result
    studs=detect_studs(image,masks,multi_contrast=True)
    hand=np.any(hands,axis=0) if len(hands) else np.zeros(image.shape[:2],bool)
    for i,mask in enumerate(masks):
        if not mask.any():continue
        grid=fit_lattice([s for s in studs if s['instance']==i],mask)
        if not grid['valid']:continue
        roles=[r for r,shape in templates.items() if shape==sorted([grid['cols'],grid['rows']])]
        if not roles:continue
        cols,rows=grid['cols'],grid['rows']
        corners=np.float32([[[-.5,-.5],[cols-.5,-.5],[cols-.5,rows-.5],[-.5,rows-.5]]])
        polygon=cv2.perspectiveTransform(corners,np.asarray(grid['matrix']))[0]
        region=np.zeros(image.shape[:2],np.uint8);cv2.fillConvexPoly(region,np.rint(polygon).astype(int),1)
        region=region.astype(bool)
        others=np.any(np.delete(masks,i,axis=0),axis=0) if len(masks)>1 else np.zeros_like(region)
        occupied=float((region&(others|hand)).sum()/max(1,region.sum()))
        clipped=mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()
        clear=occupied<=.01 and not clipped
        result['audits'].append(dict(instance=i,roles=roles,dimensions=[cols,rows],
            clear=clear,occupiedFraction=occupied,polygon=polygon.tolist(),
            reason='visible_unoccupied_receiving_face' if clear else 'receiving_face_obstructed'))
        if clear:
            for role in roles:result['clearReceivers'].setdefault(role,[]).append(i)
    return result
