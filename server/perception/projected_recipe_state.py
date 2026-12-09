"""Bounded appearance/2D-neighborhood hypotheses for all recipe prefixes.

All pieces, including set-aside pieces, must be explained. Projected adjacency
is NOT physical attachment. This adapter can propose a visual stage, not certify
an assembly graph or complete a protocol. No time/expected-next-state input.
"""
import math
import cv2
import numpy as np

from perception.instance_correspondence import descriptors, _distance
from perception.role_signature import audit_role, gap
from perception.visible_separation import background_corridor


def infer_projected_stage(recipe,reference_image,reference_masks,image,masks,*,max_search=20000,
                          hands=None,visible_gaps=False,mode='remove',background_modes=False,registered_identity=False,
                          receiver_clearance=None):
    if mode not in ('remove','assemble'):raise ValueError('Unknown action mode')
    if type(max_search) is not int or max_search<1:raise ValueError('Positive search budget required')
    ref,cur=descriptors(reference_image,reference_masks),descriptors(image,masks)
    parts={p.id:p.finalCandidate for p in recipe.parts}
    base=dict(valid=False,scope='appearance_and_projected_layout_hypothesis',identityVerified=False,
              physicalCompletion=False,canAdvanceStep=False,explored=0,candidates=[])
    if not recipe.usable or any(i not in ref for i in parts.values()):return dict(base,reason='invalid_reference_inventory')
    if len(parts)!=len(cur):return dict(base,reason='incomplete_or_extra_inventory',expected=len(parts),observed=len(cur))
    if not 1<=len(parts)<=12:return dict(base,reason='unsupported_inventory_size')
    costs={key:{i:float(_distance(ref[r],d)) for i,d in cur.items()} for key,r in parts.items()}
    order=sorted(parts,key=lambda key:sum(v<=1.25 for v in costs[key].values()))
    mappings=[];explored=0;exhausted=False
    def visit(index,mapping,used):
        nonlocal explored,exhausted
        if explored>=max_search:exhausted=True;return
        explored+=1
        if index==len(order):mappings.append(dict(mapping));return
        key=order[index]
        for i,cost in sorted(costs[key].items(),key=lambda pair:pair[1]):
            if cost<=1.25 and i not in used:visit(index+1,dict(mapping,**{key:i}),used|{i})
    visit(0,{},set())
    base['explored']=explored
    if exhausted:return dict(base,reason='identity_search_exhausted')
    if not mappings:return dict(base,reason='no_appearance_bijection')
    # Shared distance matrix keeps graph evaluation independent of target names.
    distances={(a,b):max(gap(masks[a],masks[b]),gap(masks[b],masks[a])) for a in cur for b in cur if a!=b}
    separation_cache={}
    def separated(a,b):
        if distances[a,b]>=.35:return True
        if not visible_gaps or distances[a,b]<=.15:return False
        key=tuple(sorted((a,b)))
        if key not in separation_cache:
            separation_cache[key]=background_corridor(image,masks,*key,hands=hands,background_modes=background_modes)
        return separation_cache[key]['valid']
    matches=[]
    audit_cache={}
    for stage in range(len(recipe.steps)+1):
        retained=recipe.initialParts+[s.targetId for s in recipe.steps[:stage]]
        removed=[id for id in parts if id not in retained]
        for mapping in mappings:
            clear={mapping[r] for r,ids in (receiver_clearance or {}).items()
                if r in recipe.initialParts and r in mapping and mapping[r] in ids}
            # A fully observed unoccupied first receiving face contradicts an
            # already occupied first placement. It never certifies disengagement.
            if clear and stage>0 and any(mapping[r] in clear for r in recipe.steps[0].receiverIds):continue
            active=[mapping[id] for id in retained]
            reached={active[0]}
            while True:
                extended=reached|{i for i in active if any(i!=j and distances[i,j]<=.15 for j in reached)}
                if extended==reached:break
                reached=extended
            if len(reached)!=len(active):continue
            if any(not (stage==0 and a in clear) and not separated(mapping[id],a) for id in removed for a in active):continue
            audits={}
            if stage>0:
                for key in retained:
                    cache_key=(stage,key,mapping[key])
                    if cache_key not in audit_cache:
                        audit_cache[cache_key]=audit_role(reference_image,reference_masks,image,masks,
                            parts[key],mapping[key],[parts[id] for id in retained])
                    audits[key]=audit_cache[cache_key]
                if any(not audit['valid'] for audit in audits.values()):continue
            matches.append(dict(stage=stage,mapping=mapping,audits=audits))
    base['candidates']=[dict(stage=m['stage'],mapping=m['mapping']) for m in matches]
    base['gapAudits']=[dict(first=a,second=b,**value) for (a,b),value in separation_cache.items()]
    stages={m['stage'] for m in matches}
    if len(stages)!=1:return dict(base,reason='no_unique_projected_stage')
    stage=next(iter(stages))
    step=recipe.next_target(stage,mode)
    if step is None:return dict(base,valid=True,stage=stage,targetId='',candidate=-1,reason='initial_visual_layout_only')
    targets={m['mapping'][step.targetId] for m in matches}
    if registered_identity and mode=='remove' and stage==len(recipe.steps) and len(targets)>1:
        from perception.registered_inventory import registered_inventory
        evidence=registered_inventory(reference_image,reference_masks,image,masks,parts,matches)
        base['registeredIdentity']=evidence
        if evidence['valid']:
            matches=[matches[i] for i in evidence['accepted']]
            base['candidates']=[dict(stage=m['stage'],mapping=m['mapping']) for m in matches]
            targets={m['mapping'][step.targetId] for m in matches}
    if len(targets)!=1:return dict(base,reason='ambiguous_projected_target')
    current=next(iter(targets))
    # A loose assembly target must NOT be required to already occupy its final
    # neighborhood. Its identity is provisional and must agree in every mapping.
    role=matches[0]['audits'][step.targetId] if mode=='remove' else dict(valid=True,
        scope='unanimous_loose_target_in_full_inventory_mapping',identityVerified=False,
        reason='compatible_loose_assembly_target',mappingCount=len(matches))
    return dict(base,valid=True,stage=stage,targetId=step.targetId,candidate=current,
                reason='unanimous_projected_next_piece',roleAudit=role)
