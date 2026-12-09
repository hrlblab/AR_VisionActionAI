"""Reviewed, evidence-bound multi-plane programs for causal camera guidance."""
import json
import numpy as np
from agent.lego_live import digest
from perception.recipe_identity import partial_mapping
from perception.multiplane_contacts import locate,resolve_equivalence
from perception.video_reference_selection import hand_proximity
from perception.projected_recipe_state import gap


def validate_surface_review(root,manifest,key,spec,evidence):
    if evidence.get('schema')!='reviewed-surface-evidence-v1':return False
    for field in ('review','candidates'):
        if evidence.get(field) not in manifest['files']:raise ValueError('Unbound reviewed surface evidence')
    review=json.loads((root/evidence['review']).read_text())
    candidates=json.loads((root/evidence['candidates']).read_text())
    if (review.get('schema')!='reviewed-multiplane-program-v1' or
            review.get('candidatesSha256')!=digest(root/evidence['candidates']) or
            evidence.get('reviewer')!=review.get('reviewer') or evidence.get('targetId')!=key):
        raise ValueError('Reviewed surface input mismatch')
    approvals=[r for r in review['surfaces'] if r['targetId']==key and r['frame']==evidence['frame'] and
               r['cellId']==spec['cell']['id'] and r['decision']=='approve_visual_proposal' and r.get('evidence')]
    stages=[s for s in candidates['steps'] if s['targetId']==key]
    rows=[r for s in stages for r in s['frames'] if r['frame']==evidence['frame']]
    if len(approvals)!=1 or len(rows)!=1 or spec['cell'] not in rows[0]['cells']:
        raise ValueError('No bound review for candidate cell')
    row=rows[0]
    if (not row['identity']['valid'] or spec['receiverInstances']!=row['receiverInstances'] or
            any(digest(root/spec[f])!=row['row'][f+'Sha256'] for f in ('image','masks'))):
        raise ValueError('Reviewed surface differs from teaching frame')
    return True


def validate_program(root,manifest,plan,surfaces,recipe,reference,reference_masks):
    config=manifest.get('planeProgram')
    if config is None:return False
    if config.get('schema')!='independent-receiving-planes-v1' or config.get('review') not in manifest['files']:
        raise ValueError('Unbound independent-plane program')
    if plan is None or set(surfaces)!={s.targetId for s in recipe.steps}:
        raise ValueError('Independent-plane program requires the complete reviewed protocol')
    review=json.loads((root/config['review']).read_text())
    if review.get('schema')!='reviewed-multiplane-program-v1':raise ValueError('Unknown geometry review')
    from itertools import product
    if set(review['boxes'])!=set(plan.parts):raise ValueError('Review role mismatch')
    for role,(lo,hi) in review['boxes'].items():
        if sorted(product(*(range(lo[i],hi[i]) for i in range(3))))!=plan.parts[role]:
            raise ValueError('Plan volumes differ from reviewed geometry')
    from perception.multiplane_contacts import surface_state
    audits=[]
    for stage,step in enumerate(recipe.steps):
        surface_state(plan,recipe,stage)
        image,masks,spec=surfaces[step.targetId]
        present=recipe.initialParts+[s.targetId for s in recipe.steps[:stage]]
        identity=partial_mapping(recipe,reference,reference_masks,image,masks,present)
        bindings=identity.get('alternatives',[])
        if not 1<=len(bindings)<=8:raise ValueError('Teaching plane inventory cannot be grounded')
        expected=np.asarray(spec['cell']['centers'])
        pitch=min(np.linalg.norm(a-b) for i,a in enumerate(expected) for b in expected[i+1:])
        supported=[]
        for alternative in bindings:
            if any(alternative['mapping'][r]!=i for r,i in spec['receiverInstances'].items()):continue
            observation=locate(plan,recipe,stage,image,masks,[],alternative['mapping'],reference_only=True)
            for candidate in observation.get('candidates',[]):
                distances=np.linalg.norm(expected[:,None]-np.asarray(candidate['studCenters'])[None,:],axis=2)
                if len(set(distances.argmin(axis=1)))==4 and distances.min(axis=1).max()<=max(2,.15*pitch):
                    supported.append(candidate)
        if not supported:raise ValueError('Reviewed target does not fit its own independently observed plane: '+step.targetId)
        audits.append(dict(targetId=step.targetId,height=supported[0]['height'],matchedRims=supported[0]['matchedRims'],
                           sourceImageSha256=digest(root/spec['image']),reviewedCellId=spec['cell']['id']))
    return dict(planes=audits,physicalCompletion=False)


def analyze(protocol,image,masks,hands,binding):
    match=partial_mapping(protocol.recipe,protocol.reference,protocol.masks,image,masks,[p.id for p in protocol.recipe.parts])
    analysis=dict(state=-1,visibility='uncertain',reason='plane_inventory_unresolved',identity=match,
                  physicalCompletion=False,protocolRotation=dict(protocol.rotation_audit))
    mappings=[a['mapping'] for a in match.get('alternatives',[])]
    if not 1<=len(mappings)<=8:return analysis,dict(allowed=False,reason=analysis['reason'])
    hand=np.any(hands,axis=0) if len(hands) else np.zeros(image.shape[:2],bool)
    observations=[];accepted=[]
    from perception.stud_geometry import detect_studs
    studs=detect_studs(image,masks,multi_contrast=True,color_contrast=True)
    for mapping in mappings:
        for stage,step in enumerate(protocol.recipe.steps):
            present=protocol.recipe.initialParts+[s.targetId for s in protocol.recipe.steps[:stage]]
            # Holding the next loose piece is allowed; covering an installed
            # receiver is not. No physical completion is inferred from a hand.
            if any(hand_proximity(masks[mapping[r]],hand)[0]>.01 for r in present):
                observations.append(dict(stage=stage,reason='plane_installed_part_occluded'));continue
            adjacent=all(max(gap(masks[mapping[s.targetId]],masks[mapping[r]]),
                             gap(masks[mapping[r]],masks[mapping[s.targetId]]))<=.15
                         for s in protocol.recipe.steps[:stage] for r in s.receiverIds)
            if not adjacent:
                observations.append(dict(stage=stage,reason='plane_prefix_not_adjacent'));continue
            observed=locate(protocol.rotation_plan,protocol.recipe,stage,image,masks,hands,mapping,observed_studs=studs)
            resolution=resolve_equivalence(protocol.rotation_plan,observed.get('candidates',[]),stage)
            observations.append(dict(stage=stage,observation=observed,resolution=resolution))
            if resolution['valid'] or resolution['reason']=='plane_destination_obstructed':accepted.append((stage,resolution,mapping))
    analysis['planeObservations']=observations
    if len(accepted)!=1:
        if not accepted and len(mappings)==1 and not any(hand_proximity(masks[i],hand)[0]>.01 for i in mappings[0].values()):
            # Terminal appearance/layout evidence is kept separate from contact
            # localization. No installation surface exists at the final stage.
            from perception.projected_recipe_state import infer_projected_stage
            selected=np.zeros_like(masks)
            for i in mappings[0].values():selected[i]=masks[i]
            terminal=infer_projected_stage(protocol.recipe,protocol.reference,protocol.masks,image,selected,
                hands=hands,visible_gaps=True,mode='assemble',background_modes=True,registered_identity=True)
            if terminal['valid'] and terminal['stage']==len(protocol.recipe.steps):
                analysis.update(state=terminal['stage'],visibility='clear',reason='terminal_visual_layout_only',projected=terminal)
                return analysis,dict(allowed=False,reason='terminal_visual_layout_only')
        analysis['reason']='plane_no_unique_visual_prefix'
        return analysis,dict(allowed=False,reason=analysis['reason'])
    stage,resolution,mapping=accepted[0];step=protocol.recipe.steps[stage]
    analysis.update(state=stage,visibility='clear',reason='measured_receiving_plane_visual_prefix',
                    projected=dict(valid=True,stage=stage,targetId=step.targetId,candidate=mapping[step.targetId],candidates=[dict(mapping=mapping)]))
    if not resolution['valid']:return analysis,dict(allowed=False,reason=resolution['reason'])
    cell=resolution['selected']
    if binding is None or binding.protocol_id is None and stage!=0:
        return analysis,dict(allowed=False,reason='rotation_requires_initial_binding')
    if binding.protocol_id is not None and binding.protocol_id!=protocol.id:raise ValueError('Changed plane-program session')
    if binding.protocol_id is None:binding.pending=(protocol.id,protocol.rotation_plan,0,{})
    analysis['protocolRotation']=dict(status='bound' if binding.protocol_id else 'equivalent',planId=protocol.rotation_plan.id,
        allStepsBound=True,reason=resolution['reason'],planeHeight=cell['height'],matchedRims=cell['matchedRims'],
        requiresTaskConfirmation=False,geometrySource='independently_observed_receiving_plane',physicalCompletion=False)
    part=next(p for p in protocol.recipe.parts if p.id==step.targetId)
    return analysis,dict(allowed=True,reason=resolution['reason'],target=step.targetId,purpose='proposal',geometry=dict(
        polygon=cell['polygon'],studCenters=cell['studCenters'],kind='propose_place',projectionType='observed_stud_contact',
        fullPartFootprint=True,regionLabel='PLACE '+part.description+' / ALIGN RINGS'))
