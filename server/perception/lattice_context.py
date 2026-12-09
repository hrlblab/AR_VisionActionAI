"""Conservative 2D stud-constellation constraints, not mechanical attachment proof.

Only recipe-prefix neighbors with unanimous identities in BOTH views may orient
a receiver. Loose parts and expected future placements supply no evidence.
"""
import cv2
import numpy as np

from perception.projected_recipe_state import infer_projected_stage
from perception.stud_geometry import detect_studs


def prefix_neighbors(recipe, stage, receiver):
    retained=set(recipe.initialParts)|{s.targetId for s in recipe.steps[:stage]}
    neighbors=set()
    for step in recipe.steps[:stage]:
        for other in step.receiverIds:
            if step.targetId==receiver:neighbors.add(other)
            if other==receiver:neighbors.add(step.targetId)
    return sorted((neighbors&retained)-{receiver})


def consensus_instance(projected, role):
    mappings=projected.get('candidates',[])
    if not projected.get('valid') or not mappings:return None
    ids={m.get('mapping',{}).get(role) for m in mappings}
    return next(iter(ids)) if len(ids)==1 and None not in ids else None


def _rims(image,mask):
    if (not mask.any() or mask[0].any() or mask[-1].any()
            or mask[:,0].any() or mask[:,-1].any()):return []
    return [s['center'] for s in detect_studs(image,np.array([mask]),multi_contrast=True)]


def reference_context(recipe,stage,receiver,reference,reference_masks,surface_image,surface_masks,receiver_instance):
    roles=prefix_neighbors(recipe,stage,receiver)
    result=dict(scope='projected_prefix_neighbor_studs',physicalAttachmentVerified=False,
                stage=stage,receiver=receiver,anchors=[],reason='no_prefix_neighbors')
    if not roles:return result
    state=infer_projected_stage(recipe,reference,reference_masks,surface_image,surface_masks,
        visible_gaps=True,mode='assemble',background_modes=True)
    if (not state['valid'] or state['stage']!=stage
            or consensus_instance(state,receiver)!=receiver_instance):
        return dict(result,reason='reference_context_stage_or_identity_unresolved')
    for role in roles:
        instance=consensus_instance(state,role)
        if instance is None:continue
        points=_rims(surface_image,surface_masks[instance])
        if 4<=len(points)<=20:
            result['anchors'].append(dict(role=role,referenceInstance=instance,referencePoints=points))
    result['reason']='reference_context_available' if result['anchors'] else 'reference_neighbor_rims_unresolved'
    return result


def observe_context(context,projected,image,masks):
    result=dict(scope=context['scope'],physicalAttachmentVerified=False,anchors=[],
                reason=context['reason'],unavailable=[])
    if not projected.get('valid') or projected.get('stage')!=context['stage']:
        return dict(result,reason='current_context_stage_unresolved')
    for anchor in context['anchors']:
        instance=consensus_instance(projected,anchor['role'])
        if instance is None:
            result['unavailable'].append(dict(role=anchor['role'],reason='identity_ambiguous'));continue
        points=_rims(image,masks[instance])
        if not 4<=len(points)<=20 or len(points)!=len(anchor['referencePoints']):
            result['unavailable'].append(dict(role=anchor['role'],reason='neighbor_rims_incomplete'));continue
        result['anchors'].append(dict(anchor,currentInstance=instance,currentPoints=points))
    return result


def _point_error(matrix,reference,current,reference_pitch,current_pitch):
    reference=np.asarray(reference,np.float32);current=np.asarray(current,np.float32)
    if (reference.ndim!=2 or reference.shape[1:]!=(2,) or reference.shape!=current.shape
            or not 4<=len(reference)<=20 or not np.isfinite(reference).all()
            or not np.isfinite(current).all()):return None
    if any(cv2.contourArea(cv2.convexHull(p))<.5*pitch**2
           for p,pitch in ((reference,reference_pitch),(current,current_pitch))):return None
    try:
        inverse=np.linalg.inv(matrix)
    except np.linalg.LinAlgError:return None
    # Reject a projective horizon passing through the observed context.
    for points,transform in ((reference,matrix),(current,inverse)):
        z=np.c_[points,np.ones(len(points))]@transform[2]
        if (abs(z)<1e-6).any() or not ((z>0).all() or (z<0).all()):return None
    prediction=cv2.perspectiveTransform(reference[None],matrix)[0]
    distance=np.linalg.norm(prediction[:,None]-current[None,:],axis=2)
    nearest=distance.argmin(axis=1)
    if len(set(nearest.tolist()))!=len(reference):return None
    if not np.array_equal(distance.argmin(axis=0)[nearest],np.arange(len(reference))):return None
    back=cv2.perspectiveTransform(current[nearest][None],inverse)[0]
    error=max(float(distance[np.arange(len(reference)),nearest].max()/current_pitch),
              float(np.linalg.norm(back-reference,axis=1).max()/reference_pitch))
    return error if np.isfinite(error) else None


def resolve_context(lattice,context):
    """Resolve a physical cell, not necessarily the full orientation of a brick.

    Strict support and relaxed exclusion leave a margin against near-ties.
    All hypotheses, including occluded/occupied target cells, participate.
    """
    result=dict(resolved=False,reason='placement_view_confirmation_required',
        scope='2d_neighbor_stud_constellation',physicalCompletion=False,context=context,
        supportToleranceStuds=.15,exclusionToleranceStuds=.35,hypotheses=[])
    hypotheses=lattice.get('symmetryHypotheses',[])
    if not lattice.get('valid') or not hypotheses:return result
    keys={tuple(h['studIds']) for h in hypotheses}
    # A central cell can be invariant under all receiver symmetries.
    if len(keys)==1:
        key=next(iter(keys));basis='symmetry_invariant_contact'
    else:
        # A partially hidden or ambiguous known anchor cannot be silently dropped.
        if context.get('unavailable'):
            return dict(result,reason='placement_context_incomplete')
        if not context.get('anchors'):
            return dict(result,reason='placement_context_unavailable')
        strong=set();possible=set()
        for h in hypotheses:
            errors=[_point_error(np.asarray(h['referenceToCurrent'],np.float64),
                    a['referencePoints'],a['currentPoints'],
                    lattice['referenceLattice']['pitch'],lattice['currentLattice']['pitch'])
                    for a in context['anchors']]
            error=max(errors) if all(e is not None for e in errors) else None
            key=tuple(h['studIds'])
            result['hypotheses'].append(dict(studIds=list(key),maxErrorStuds=error))
            if error is not None and error<=.35:possible.add(key)
            if error is not None and error<=.15:strong.add(key)
        if len(possible)!=1 or strong!=possible:
            return dict(result,reason='placement_context_conflict' if not possible else 'placement_context_ambiguous')
        key=next(iter(possible));basis='prefix_neighbor_stud_consensus'
    chosen=next((c for c in lattice['candidates'] if tuple(sorted(c['studIds']))==key),None)
    if chosen is None:return dict(result,reason='placement_context_target_blocked')
    return dict(result,resolved=True,reason='current_stud_topology_target',basis=basis,selected=chosen)
