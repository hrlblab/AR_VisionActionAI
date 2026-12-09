"""Projected contact evidence for distinctive-color, upright block assemblies.

Image-down support is an explicit restricted-camera assumption, not a 3D solver.
"""
import cv2
import numpy as np


def appearance(image,mask):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[mask].astype(float)
    if not len(hsv): raise ValueError('Empty instance mask')
    theta=hsv[:,0]*np.pi/90
    vector=np.array([(np.cos(theta)*hsv[:,1]).mean(),(np.sin(theta)*hsv[:,1]).mean()])
    return (vector/max(np.linalg.norm(vector),1)*np.median(hsv[:,1])).tolist()


def primitive_ids(masks):
    keep=[]
    for i,mask in enumerate(masks):
        area=int(mask.sum())
        if not area: continue
        if any((mask & masks[j]).sum()/max((mask | masks[j]).sum(),1)>.9 for j in keep):
            continue
        children=[m for j,m in enumerate(masks) if j!=i and 0<m.sum()<.85*area
                  and (m&mask).sum()/m.sum()>.85]
        if len(children)>=2 and (np.any(children,axis=0)&mask).sum()/area>.8: continue
        keep.append(i)
    return keep


def appearance_masks(masks):
    """Keep parent IDs, but exclude nested parts from their color measurements.

    A parent may be a partly occluded base, not a duplicate to discard. Its
    residual pixels describe that base; overlapping child pixels do not.
    """
    result=[]
    for i,mask in enumerate(masks):
        clean=mask.copy()
        area=int(mask.sum())
        for j,child in enumerate(masks):
            size=int(child.sum())
            if i!=j and 0<size<.85*area:
                clean &= ~child
        result.append(clean)
    return result


def added_instance(before_image,before_masks,after_image,after_masks):
    before_colors=appearance_masks(before_masks)
    after_colors=appearance_masks(after_masks)
    old=[appearance(before_image,before_colors[i]) for i in primitive_ids(before_masks) if before_colors[i].any()]
    if not old: return dict(valid=False,reason='no_previous_instances')
    candidates=[]
    for i in primitive_ids(after_masks):
        if not after_colors[i].any(): continue
        feature=appearance(after_image,after_colors[i])
        distance=min(float(np.linalg.norm(np.array(feature)-v)) for v in old)
        candidates.append(dict(instance=i,distance=distance,appearance=feature))
    candidates.sort(key=lambda c:c['distance'],reverse=True)
    if (not candidates or candidates[0]['distance']<25 or
            len(candidates)>1 and candidates[0]['distance']-candidates[1]['distance']<15):
        return dict(valid=False,reason='ambiguous_added_appearance',candidates=candidates)
    return dict(valid=True,instance=candidates[0]['instance'],candidates=candidates,
                assumption='one distinctively colored added part; repeated colors abstain')


def projected_receivers(masks,added):
    """Measure other visible instances immediately below the new part's silhouette.

    Side-by-side contact at a vertical side is not a broad lower-boundary support.
    Pixel adjacency is evidence of projected support, not proof of attachment.
    """
    target=masks[added]
    ys,xs=np.where(target)
    if not len(xs): return dict(valid=False,reason='empty_added_mask',receivers=[])
    width=int(xs.max()-xs.min()+1)
    reach=max(2,min(8,round((ys.max()-ys.min()+1)*.06)))
    lower=[]
    for x in range(int(xs.min()),int(xs.max())+1):
        rows=np.where(target[:,x])[0]
        if len(rows): lower.append([x,int(rows[-1])])
    evidence=[]
    for i in primitive_ids(masks):
        if i==added: continue
        points=[]
        for x,y in lower:
            if masks[i][y+1:min(target.shape[0],y+reach+1),x].any(): points.append([x,y])
        fraction=len(points)/max(width,1)
        if fraction>=.18:
            support_x=np.where(masks[i])[1]
            support_width=int(support_x.max()-support_x.min()+1)
            evidence.append(dict(instance=i,boundaryCoverage=fraction,points=points,
                                 localSpanCoverage=len(points)/min(width,support_width)))
    coverage=sum(r['boundaryCoverage'] for r in evidence)
    # An overhanging part can cover a narrower receiver completely. Retain
    # broad, centered contact evidence instead of lowering the global cutoff.
    contact_x=[p[0] for r in evidence for p in r['points']]
    centered=bool(contact_x) and bool(min(contact_x)<=(xs.min()+xs.max())/2<=max(contact_x))
    local=bool(evidence) and all(r['localSpanCoverage']>=.65 for r in evidence) and centered
    valid=1<=len(evidence)<=2 and (coverage>=.65 or local)
    return dict(valid=valid,reason='projected_lower_boundary_support' if valid else 'insufficient_projected_support',
                receivers=evidence,totalCoverage=coverage,reachPixels=reach,
                supportMode='broad_boundary' if coverage>=.65 else 'local_centered_span' if local else 'unresolved',
                lowerBoundary=lower,assumption='upright blocks; support lies image-down; reference shows stable desired state')


def match_receivers(goal_image,goal_masks,receiver_ids,current_image,current_masks):
    def normalized(feature):
        feature=np.array(feature)
        saturation=np.linalg.norm(feature)
        # Saturated plastic changes brightness/saturation across views. Preserve
        # hue while separating it from low-saturation white/gray instances.
        return feature*200/saturation if saturation>=90 else feature
    matches=[]
    goal_colors=appearance_masks(goal_masks)
    current_colors=appearance_masks(current_masks)
    for ref in receiver_ids:
        if not goal_colors[ref].any():
            return dict(valid=False,reason='empty_support_appearance',matches=matches)
        feature=normalized(appearance(goal_image,goal_colors[ref]))
        distances=sorted((float(np.linalg.norm(feature-normalized(appearance(current_image,current_colors[i])))),i)
                         for i in primitive_ids(current_masks) if current_colors[i].any())
        if (not distances or distances[0][0]>30 or
                len(distances)>1 and distances[1][0]-distances[0][0]<12):
            return dict(valid=False,reason='ambiguous_support_identity',matches=matches,distances=distances)
        matches.append(dict(reference=ref,current=distances[0][1],distance=distances[0][0]))
    if len({m['current'] for m in matches})!=len(matches):
        return dict(valid=False,reason='nonunique_support_identity',matches=matches)
    return dict(valid=bool(matches),matches=matches)


def filter_cells(cells,masks,matched_ids):
    accepted=[]
    details=[]
    primitives=primitive_ids(masks)
    for cell in cells:
        owners=[]
        for x,y in cell['centers']:
            members=[(int(masks[i].sum()),i) for i in primitives if masks[i][round(y),round(x)]]
            owners.append(min(members)[1] if members else -1)
        valid=(-1 not in owners and set(owners)==set(matched_ids))
        details.append(dict(cell=cell['id'],owners=owners,supportsMatch=valid))
        if valid: accepted.append(cell['id'])
    return dict(unique=len(accepted)==1,cell=accepted[0] if len(accepted)==1 else None,
                compatible=accepted,details=details)


def upright_chain(masks,exclude=()):
    """Return a unique projected vertical order, never infer hidden connections."""
    clean=appearance_masks(masks)
    items=[]
    for i in primitive_ids(masks):
        if i in exclude: continue
        ys,xs=np.where(clean[i])
        if len(xs)<16: return None
        items.append(dict(id=i,y=float(np.median(ys)),height=int(ys.max()-ys.min()+1),
                          left=int(xs.min()),right=int(xs.max()+1)))
    if not items: return None
    items.sort(key=lambda item:item['y'])
    for a,b in zip(items,items[1:]):
        overlap=min(a['right'],b['right'])-max(a['left'],b['left'])
        width=min(a['right']-a['left'],b['right']-b['left'])
        if overlap<.5*width or b['y']-a['y']<.25*min(a['height'],b['height']):
            return None
    return [item['id'] for item in items]


def match_support_chain(goal_masks,receiver_ids,added_id,before_masks,current_masks):
    """Conditional identity for an already verified, upright single-column state.

    Require the same visible chain in BEFORE, AFTER minus the added part, and
    CURRENT. This is not a replacement for the state verifier or physical checks.
    """
    goal=upright_chain(goal_masks,exclude=(added_id,))
    before=upright_chain(before_masks)
    current=upright_chain(current_masks)
    if (not goal or not before or not current or len(goal)!=len(before) or len(goal)!=len(current)
            or any(i not in goal for i in receiver_ids)):
        return dict(valid=False,reason='not_a_complete_unambiguous_upright_chain',matches=[])
    return dict(valid=True,method='verified_state_upright_chain',
                referenceOrder=goal,beforeOrder=before,currentOrder=current,
                matches=[dict(reference=i,before=before[goal.index(i)],current=current[goal.index(i)])
                         for i in receiver_ids],
                assumption='Same verified state; upright single-column visible instances. Not physical attachment proof.')
