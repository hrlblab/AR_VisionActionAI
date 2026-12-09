"""Bounded partial recipe assignment; unrelated detections are not task roles."""
import itertools
from perception.instance_correspondence import descriptors,_distance


def partial_mapping(recipe,reference,reference_masks,image,masks,roles):
    rd=descriptors(reference,reference_masks);cd=descriptors(image,masks)
    cd={i:d for i,d in cd.items() if not (masks[i][0].any() or masks[i][-1].any() or
                                        masks[i][:,0].any() or masks[i][:,-1].any())}
    options={r:sorted([(float(_distance(rd[next(p.finalCandidate for p in recipe.parts if p.id==r)],d)),i)
                      for i,d in cd.items()],key=lambda x:x[0]) for r in roles}
    choices=[[(cost,i) for cost,i in options[r] if cost<=1.25] for r in roles]
    count=1
    for v in choices:count*=len(v)
    if count>20000:return dict(valid=False,mapping={},margin=0,costs=options,reason='identity_search_budget')
    fits=[]
    for group in itertools.product(*choices):
        if len({i for cost,i in group})!=len(roles):continue
        fits.append((sum(cost for cost,i in group),{r:i for r,(cost,i) in zip(roles,group)}))
    fits.sort(key=lambda x:x[0])
    margin=fits[1][0]-fits[0][0] if len(fits)>1 else 99.
    return dict(valid=bool(fits) and margin>.2,mapping=fits[0][1] if fits else {},
                margin=margin,costs=options,alternatives=[dict(cost=cost,mapping=mapping) for cost,mapping in fits
                    if cost<=fits[0][0]+.2] if fits else [],
                method='partial_role_assignment_with_margin',identityVerified=False)
