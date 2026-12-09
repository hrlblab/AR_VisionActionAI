"""Fit the current exposed receiving plane to a complete object-relative plan.

No base homography is reused at a different height. Outputs are 2D placement
proposals with current measured contact rims, not physical engagement proof.
"""
import cv2
import numpy as np
from perception.stud_geometry import detect_studs,contact_geometry
from perception.contact_cells import enumerate_cells


def surface_state(plan, recipe, stage):
    step=plan.steps[stage]
    present=recipe.initialParts+[s.targetId for s in recipe.steps[:stage]]
    contacts=[(role,c) for role,cells in step['contacts'].items() for c in cells]
    heights={c[2] for role,c in contacts}
    if len(heights)!=1 or len(contacts)!=4:
        raise ValueError('One four-contact receiving plane required for this renderer')
    height=heights.pop()
    occupied={c for role in present for c in plan.parts[role]}
    exposed=[(role,(x,y,z+1)) for role in present for x,y,z in plan.parts[role]
             if z+1==height and (x,y,z+1) not in occupied]
    return dict(step=step,present=present,height=height,contacts=contacts,exposed=exposed)


def _rectangle(cells):
    xy=np.asarray(cells,float)[:,:2];lo=xy.min(axis=0)-.5;hi=xy.max(axis=0)+.5
    return np.float32([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])


def _region(shape,poly):
    if (not np.isfinite(poly).all() or not cv2.isContourConvex(np.float32(poly)) or
            (poly<0).any() or (poly>=[shape[1],shape[0]]).any()):return None
    out=np.zeros(shape,np.uint8);cv2.fillConvexPoly(out,np.rint(poly).astype(np.int32),1)
    return out.astype(bool)


def locate(plan,recipe,stage,image,masks,hands,mapping,observed_studs=None,reference_only=False):
    state=surface_state(plan,recipe,stage)
    h,w=image.shape[:2];hand=np.any(hands,axis=0) if len(hands) else np.zeros((h,w),bool)
    roles={r for r,c in state['exposed']}
    if not roles<=set(mapping):return dict(valid=False,reason='plane_receiver_identity_missing')
    ids={mapping[r] for r in roles}
    all_studs=observed_studs if observed_studs is not None else detect_studs(image,masks,multi_contrast=True,color_contrast=True)
    studs=[s for s in all_studs if s['instance'] in ids]
    if not 4<=len(studs)<=24:return dict(valid=False,reason='plane_rims_missing_or_cluttered',rimCount=len(studs))
    cells=enumerate_cells(studs,image.shape,scale_consistent=True)
    contact=np.float32([c[:2] for r,c in state['contacts']])
    hull=cv2.convexHull(contact).reshape(-1,2)
    if hull.shape!=(4,2):return dict(valid=False,reason='plane_contact_not_rectangular')
    expected=np.float32([c[:2] for r,c in state['exposed']])
    observed=np.float32([s['center'] for s in studs]);solutions=[];rejections={}
    def reject(reason):rejections[reason]=rejections.get(reason,0)+1
    for cell in cells:
        quad=cv2.convexHull(np.float32(cell['centers'])).reshape(4,2)
        for shift in range(4):
            matrix=cv2.getPerspectiveTransform(hull,np.roll(quad,shift,axis=0))
            prediction=cv2.perspectiveTransform(expected[None],matrix)[0]
            pitch=min(np.linalg.norm(a-b) for i,a in enumerate(quad) for b in quad[i+1:])
            distances=np.linalg.norm(prediction[:,None]-observed[None,:],axis=2)
            for i,(role,c) in enumerate(state['exposed']):
                distances[i,[j for j,s in enumerate(studs) if s['instance']!=mapping[role]]]=float('inf')
            nearest=distances.argmin(axis=1)
            # Four noisy seed rims extrapolate poorly across a long receiver.
            # Broader sub-half-pitch association is provisional; the refitted
            # plane still has tight residual and independent held-out checks.
            found=distances.min(axis=1)<=max(2,.4*pitch)
            if found.sum()<max(4,int(np.ceil(.75*len(expected)))) or len(set(nearest[found]))!=found.sum():
                reject('insufficient_owned_rims');continue
            matched_expected=expected[found];matched_observed=observed[nearest[found]]
            if cv2.contourArea(cv2.convexHull(matched_expected))<.4*cv2.contourArea(cv2.convexHull(expected)):continue
            # A surface predicted to be covered by an installed part must not
            # still have visible receiver rims. This rules out the loose layout.
            inverse=np.linalg.inv(matrix)
            observed_xy=cv2.perspectiveTransform(observed[None],inverse)[0]
            occupied={c for r in state['present'] for c in plan.parts[r]}
            contradicted=False
            for role in roles:
                hidden=[(x,y) for x,y,z in plan.parts[role] if z+1==state['height'] and (x,y,z+1) in occupied]
                own=[observed_xy[i] for i,s in enumerate(studs) if s['instance']==mapping[role]]
                if hidden and own and np.linalg.norm(np.asarray(own)[:,None]-np.asarray(hidden)[None,:],axis=2).min()<.18:
                    contradicted=True;break
            if contradicted:reject('visible_covered_rims');continue
            # With redundant rims, fit and independently check every held-out rim.
            if len(matched_expected)>4:
                errors=[]
                for i in range(len(matched_expected)):
                    keep=np.arange(len(matched_expected))!=i
                    fit,_=cv2.findHomography(matched_expected[keep],matched_observed[keep],0)
                    if fit is None:errors.append(float('inf'));continue
                    pred=cv2.perspectiveTransform(matched_expected[i:i+1][None],fit)[0,0]
                    errors.append(float(np.linalg.norm(pred-matched_observed[i])))
                if max(errors)>max(2,.18*pitch):reject('held_out_residual');continue
                matrix,_=cv2.findHomography(matched_expected,matched_observed,0)
                fitted=cv2.perspectiveTransform(matched_expected[None],matrix)[0]
                if np.linalg.norm(fitted-matched_observed,axis=1).max()>max(1.5,.16*pitch):
                    reject('refitted_residual');continue
            # A partial square alone has no axis identity. Its complete receiver
            # envelope must fit the installed-object silhouettes, including occluders.
            union=np.any(masks[[mapping[r] for r in state['present']]],axis=0)
            envelope_ok=True
            for role in roles:
                top=[(x,y,z+1) for x,y,z in plan.parts[role] if z+1==state['height']]
                poly=cv2.perspectiveTransform(_rectangle(top)[None],matrix)[0]
                region=_region((h,w),poly)
                if (region is None or not .25<=region.sum()/max(1,masks[mapping[role]].sum())<=4 or
                        np.count_nonzero(region&union)/max(1,region.sum())<.7):
                    envelope_ok=False;break
            if not envelope_ok:reject('receiver_envelope');continue
            predicted_contact=cv2.perspectiveTransform(contact[None],matrix)[0]
            d=np.linalg.norm(predicted_contact[:,None]-observed[None,:],axis=2);indices=d.argmin(axis=1)
            if len(set(indices))!=4 or d.min(axis=1).max()>max(1.5,.16*pitch):reject('contact_association');continue
            geom=contact_geometry(studs,[studs[i]['id'] for i in indices],image.shape,scale_consistent=True)
            if not geom['valid']:reject('contact_geometry');continue
            footprint=_rectangle(plan.parts[state['step']['targetId']])
            poly=cv2.perspectiveTransform(footprint[None],matrix)[0]
            region=_region((h,w),poly)
            if region is None:continue
            blocked=np.count_nonzero(region&hand)/max(1,region.sum())>.01
            # Loose target/other higher-level installed material cannot occupy the goal.
            target=state['step']['targetId']
            if not reference_only and target not in mapping:continue
            obstruct=[mapping[target]] if not reference_only else []
            obstruct += [mapping[r] for r in state['present'] if any(z>=state['height'] for x,y,z in plan.parts[r])]
            blocked=blocked or any(np.count_nonzero(region&masks[i])/max(1,region.sum())>.15 for i in obstruct)
            matrix/=matrix[2,2]
            if any(np.allclose(s['planeToImage'],matrix,atol=.01) for s in solutions):continue
            solutions.append(dict(polygon=poly.tolist(),studCenters=geom['centers'],contactPolygon=geom['polygon'],
                                  planeToImage=matrix.tolist(),matchedRims=int(found.sum()),height=state['height'],available=not blocked))
    return dict(valid=bool(solutions),reason='current_receiving_plane_candidates' if solutions else 'plane_no_supported_pose',
                candidates=solutions,rimCount=len(studs),expectedRims=len(expected),height=state['height'],
                candidateCells=len(cells),rejections=rejections)


def resolve_equivalence(plan,solutions,stage):
    if not solutions:return dict(valid=False,reason='plane_no_supported_pose')
    if plan.policy!='object_relative' or plan.fixed:
        return dict(valid=False,reason='plane_external_anchor_required')
    base=np.asarray(solutions[0]['planeToImage'])
    cx,cy=np.array(plan.center,float)/2
    turns=[]
    for solution in solutions:
        relative=np.linalg.inv(base)@np.asarray(solution['planeToImage']);relative/=relative[2,2]
        matches=[]
        for turn in range(4):
            r=np.array([[[1,0],[0,1]],[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]]][turn],float)
            expected=np.eye(3);expected[:2,:2]=r;expected[:2,2]=[cx,cy]-r@[cx,cy]
            if np.allclose(relative,expected,atol=.08) and plan.classify(turn,stage)['equivalent']:matches.append(turn)
        if len(matches)!=1:return dict(valid=False,reason='plane_inequivalent_poses',requiresTaskConfirmation=True)
        turns.append(matches[0])
    available=[s for s in solutions if s.get('available',True)]
    if not available:return dict(valid=False,reason='plane_destination_obstructed')
    return dict(valid=True,reason='current_independent_receiving_plane',selected=available[0],
                equivalentTurns=turns,physicalCompletion=False)
