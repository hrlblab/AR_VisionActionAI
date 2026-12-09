"""Whole-plan rotation admission for the camera's measured single stud plane.

The discrete verifier supports stacked structures. This adapter deliberately
does NOT project elevated contacts through a bottom-plane homography.
"""
import copy
import json
import cv2
import numpy as np
from agent.protocol_rotation import RotationPlan, ProtocolOrientation
from perception.surface_lattice import _reference, contact_candidates


def load_rotation_plan(root, manifest, recipe):
    name=manifest.get('rotationPlan')
    if name is None:
        return None, dict(status='insufficient_evidence', reason='rotation_plan_missing',
                          missing=['complete role geometry', 'all attachment cells', 'orientation constraints'])
    if name not in manifest['files']:
        raise ValueError('Unbound whole-protocol rotation plan')
    plan=RotationPlan(json.loads((root/name).read_text(encoding='utf-8')),recipe)
    return plan, dict(status='plan_validated',planId=plan.id,equivalentTurns=plan.equivalent_turns(),
                      scope='Equivalence of supplied geometry, not observed physical correctness')


def prepare_plane(plan, surfaces, recipe, frame):
    """Require accepted geometry for EVERY step and one shared measured plane."""
    missing=[s.targetId for s in recipe.steps if s.targetId not in surfaces]
    if missing:return None,dict(reason='rotation_surfaces_incomplete',missingTargets=missing)
    if not plan or not frame:return None,dict(reason='rotation_frame_missing')
    if set(frame) != {'receiverId','anchors'}:
        raise ValueError('Invalid rotation frame fields')
    root=frame['receiverId']
    if root not in recipe.initialParts:
        raise ValueError('Rotation frame must belong to an initial receiver')
    if any(s.receiverIds != [root] for s in recipe.steps):
        return None,dict(reason='rotation_multiplane_registration_required')
    image,masks,spec=surfaces[recipe.steps[0].targetId]
    if any(not np.array_equal(im,image) or not np.array_equal(ms,masks) or
           sp['receiverInstances']!=spec['receiverInstances'] for im,ms,sp in surfaces.values()):
        return None,dict(reason='rotation_common_reference_required')
    studs,grid=_reference(image.shape,image.tobytes(),masks[spec['receiverInstances'][root]].tobytes())
    if not grid['valid']:return None,dict(reason='rotation_reference_lattice_unresolved')
    anchors=frame['anchors']
    if not isinstance(anchors,list) or not 6<=len(anchors)<=20:
        raise ValueError('At least six complete root-plane anchors required')
    if any(not isinstance(a,dict) or set(a)!={'cell','pixel'} for a in anchors):
        raise ValueError('Invalid frame anchor')
    xyz=np.asarray([a['cell'] for a in anchors],dtype=float)
    pixels=np.asarray([a['pixel'] for a in anchors],dtype=float)
    if (xyz.shape!=(len(anchors),3) or pixels.shape!=(len(anchors),2) or
            not np.isfinite(xyz).all() or not np.isfinite(pixels).all() or
            not np.equal(xyz,np.rint(xyz)).all() or len(set(xyz[:,2]))!=1 or
            len(set(map(tuple,xyz)))!=len(xyz)):
        raise ValueError('Invalid planar anchor coordinates')
    root_cells=set(plan.parts[root])
    top={(x,y,z+1) for x,y,z in root_cells if (x,y,z+1) not in root_cells}
    if set(map(tuple,xyz))!=top:
        raise ValueError('Frame anchors must cover the complete initial top face')
    observed=np.float32([studs[i]['center'] for i in grid['indices']])
    distances=np.linalg.norm(pixels[:,None]-observed[None,:],axis=2)
    nearest=distances.argmin(axis=1)
    if len(pixels)!=len(observed) or len(set(nearest))!=len(pixels) or distances.min(axis=1).max()>.15*grid['pitch']:
        raise ValueError('Plan anchors do not bind observed reference studs')
    matrix,_=cv2.findHomography(xyz[:,:2].astype(np.float32),pixels.astype(np.float32),0)
    if matrix is None or np.linalg.cond(matrix)>1e10:
        raise ValueError('Degenerate rotation frame')
    projected=cv2.perspectiveTransform(xyz[None,:,:2].astype(np.float32),matrix)[0]
    if np.linalg.norm(projected-pixels,axis=1).max()>.15*grid['pitch']:
        raise ValueError('Rotation frame residual too large')
    for step in plan.steps:
        cells=step['contacts'][root]
        if len(cells)!=4 or any(c[2]!=xyz[0,2] for c in cells):
            return None,dict(reason='rotation_multiplane_registration_required')
        expected=cv2.perspectiveTransform(np.float32([[[c[0],c[1]] for c in cells]]),matrix)[0]
        actual=np.asarray(surfaces[step['targetId']][2]['cell']['centers'])
        if actual.shape!=(4,2):raise ValueError('Expected four accepted contact studs')
        d=np.linalg.norm(expected[:,None]-actual[None,:],axis=2)
        if len(set(d.argmin(axis=1)))!=4 or d.min(axis=1).max()>.15*grid['pitch']:
            raise ValueError('Whole-plan contacts differ from accepted surface geometry')
    return dict(root=root,image=image,masks=masks,spec=spec,matrix=matrix),dict(reason='rotation_camera_plane_ready')


def _proper(matrix, point):
    """Image-to-image local handedness, independent of fitted lattice axis order."""
    h=np.asarray(matrix,float)
    denominator=float(h[2] @ [*point,1])
    return abs(denominator)>1e-8 and np.linalg.det(h)/(denominator**3)>0


class CameraPlanBinding:
    def __init__(self):
        self.orientation=ProtocolOrientation()
        self.overrides={}
        self.protocol_id=None
        self.pending=None

    def resolve(self, protocol, image, masks, hands, projected, plan, plane):
        """Build all transformed step targets at once; never rebind after loss."""
        if self.protocol_id is not None:
            if self.protocol_id!=protocol.id:
                raise ValueError('Session whole-protocol binding changed')
            return dict(status='bound',reason='rotation_branch_locked',
                        planId=plan.id,allStepsBound=True)
        if projected['stage']!=0:
            return dict(status='insufficient_evidence',reason='rotation_requires_initial_binding')
        root=plane['root'];target=projected['targetId']
        indices={c['mapping'][root] for c in projected['candidates']}
        if len(indices)!=1:return dict(status='insufficient_evidence',reason='rotation_receiver_ambiguous')
        current=indices.pop()
        canonical=protocol.surfaces[target]
        ci,cm,cs=canonical
        lattice=contact_candidates(ci,cm[cs['receiverInstances'][root]],image,masks[current],
            hands,masks[projected['candidate']],cs['cell'])
        if not lattice['valid']:return dict(status='insufficient_evidence',reason='rotation_current_lattice_unresolved')
        center=np.mean(cs['cell']['centers'],axis=0)
        proper=[h for h in lattice['symmetryHypotheses'] if _proper(h['referenceToCurrent'],center)]
        if not proper:return dict(status='insufficient_evidence',reason='rotation_no_proper_registration')
        # All admissible image orientations must belong to the declared C4 orbit.
        base=np.asarray(proper[0]['referenceToCurrent'])
        grid_to_reference=plane['matrix']
        turns=[]
        for h in proper:
            relative=np.linalg.inv(grid_to_reference) @ np.linalg.inv(base) @ np.asarray(h['referenceToCurrent']) @ grid_to_reference
            relative/=relative[2,2]
            matches=[]
            cx,cy=np.array(plan.center,dtype=float)/2
            for turn in range(4):
                r=np.array([[[1,0],[0,1]],[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]]][turn],float)
                expected=np.eye(3);expected[:2,:2]=r;expected[:2,2]=[cx,cy]-r @ [cx,cy]
                if np.allclose(relative,expected,atol=.03):matches.append(turn)
            if len(matches)!=1:return dict(status='insufficient_evidence',reason='rotation_not_a_rigid_plan_symmetry')
            turns.append(matches[0])
        if any(not plan.classify(t)['equivalent'] for t in turns):
            # A true task constraint, unlike a missing target or failed registration.
            return dict(status='different',reason='rotation_task_orientation_matters',
                        requiresTaskConfirmation=True,turns=turns)
        visible={tuple(sorted(c['studIds'])) for c in lattice['candidates']}
        choices=[(h,t) for h,t in zip(proper,turns) if tuple(sorted(h['studIds'])) in visible]
        if not choices:return dict(status='insufficient_evidence',reason='rotation_targets_occluded')
        h,turn=choices[0]
        matrix=np.asarray(h['referenceToCurrent'])
        overrides={}
        for key,(im,ms,spec) in protocol.surfaces.items():
            cell=copy.deepcopy(spec['cell'])
            for field in ('polygon','centers'):
                cell[field]=cv2.perspectiveTransform(np.float32([cell[field]]),matrix)[0].tolist()
            overrides[key]=(image.copy(),masks.copy(),dict(cell=cell,receiverInstances={root:current}))
        # Pending until the repeated-observation AND freshness gate accepts it.
        self.pending=(protocol.id,plan,turn,overrides)
        return dict(status='equivalent',reason='rotation_equivalent_auto_choice',planId=plan.id,
                    turn=turn,allStepsBound=True,requiresTaskConfirmation=False,
                    physicalCompletion=False)

    def commit(self):
        if self.pending is not None:
            protocol,plan,turn,overrides=self.pending
            self.orientation.bind(protocol,plan,turn)
            self.protocol_id=protocol;self.overrides=overrides;self.pending=None

    def discard_pending(self):
        self.pending=None

    def validate_prefix(self, recipe, projected, projection, masks):
        """Installed roles must agree with this SAME registered plan branch.

        Mask/footprint overlap is a conservative 2D consistency check, not a
        connection verdict. An ambiguous symmetry may not move the prefix.
        """
        if projected['stage']==0:return dict(valid=True,reason='empty_installed_prefix')
        matrix=projection.get('referenceToCurrent')
        if matrix is None:return dict(valid=False,reason='rotation_prefix_registration_missing')
        h=np.asarray(matrix,float)
        if h.shape!=(3,3) or not np.isfinite(h).all():
            return dict(valid=False,reason='rotation_prefix_registration_missing')
        overrides=self.pending[3] if self.pending else self.overrides
        audits=[]
        for step in recipe.steps[:projected['stage']]:
            role=step.targetId
            choices={c['mapping'][role] for c in projected['candidates']}
            if len(choices)!=1 or role not in overrides:
                return dict(valid=False,reason='rotation_prefix_identity_unresolved',role=role)
            index=choices.pop()
            polygon=cv2.perspectiveTransform(np.float32([overrides[role][2]['cell']['polygon']]),h)[0]
            height,width=masks.shape[1:]
            if (not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon) or
                    (polygon<0).any() or (polygon>=[width,height]).any()):
                return dict(valid=False,reason='rotation_prefix_outside_frame',role=role)
            region=np.zeros((height,width),np.uint8)
            cv2.fillConvexPoly(region,np.rint(polygon).astype(np.int32),1)
            overlap=float(np.count_nonzero(region.astype(bool)&masks[index])/max(1,np.count_nonzero(region)))
            audits.append(dict(role=role,footprintOverlap=overlap))
            if overlap<.5:
                return dict(valid=False,reason='rotation_prefix_inconsistent',roles=audits)
        return dict(valid=True,reason='same_branch_prefix_2d_consistent',roles=audits,physicalCompletion=False)
