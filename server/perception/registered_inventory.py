"""Additional image evidence for ambiguous, fully assembled inventory mappings."""
import cv2
import numpy as np


def registered_inventory(reference,reference_masks,image,masks,roles,candidates):
    result=dict(valid=False,reason='inventory_registration_unresolved',accepted=[],physicalCompletion=False)
    rm=np.any(reference_masks[list(roles.values())],axis=0)
    ids={i for c in candidates for i in c['mapping'].values()}
    cm=np.any(masks[list(ids)],axis=0)
    sift=cv2.SIFT_create(nfeatures=800,contrastThreshold=.025)
    kernel=np.ones((3,3),np.uint8)
    rk,rd=sift.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),cv2.erode(rm.astype('uint8')*255,kernel))
    ck,cd=sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),cv2.erode(cm.astype('uint8')*255,kernel))
    if rd is None or cd is None or min(len(rd),len(cd))<12:return result
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    reverse={p.queryIdx:p.trainIdx for pair in matcher.knnMatch(cd,rd,k=2) if len(pair)==2 for p,q in [pair] if p.distance<.7*q.distance}
    matches=[p for pair in matcher.knnMatch(rd,cd,k=2) if len(pair)==2 for p,q in [pair]
        if p.distance<.7*q.distance and reverse.get(p.trainIdx)==p.queryIdx]
    if len(matches)<12:return result
    src=np.float32([rk[p.queryIdx].pt for p in matches]);dst=np.float32([ck[p.trainIdx].pt for p in matches])
    matrix,inside=cv2.findHomography(src,dst,cv2.RANSAC,2.5,maxIters=2000,confidence=.995)
    if matrix is None or inside is None or not np.isfinite(matrix).all():return result
    keep=inside.ravel().astype(bool)
    if keep.sum()<12 or keep.mean()<.75:return result
    for points,mask in ((src[keep],rm),(dst[keep],cm)):
        if cv2.contourArea(cv2.convexHull(points))/max(1,mask.sum())<.2:return result
    support=[]
    for role,idx in roles.items():
        xy=np.rint(src[keep]).astype(int)
        if sum(bool(reference_masks[idx,y,x]) for x,y in xy)>=4:support.append(role)
    if len(support)<2:return result
    size=(image.shape[1],image.shape[0])
    warped={r:cv2.warpPerspective(reference_masks[i].astype('uint8'),matrix,size,flags=cv2.INTER_NEAREST).astype(bool)
        for r,i in roles.items()}
    audits=[];accepted=[]
    for index,candidate in enumerate(candidates):
        scores={r:float((warped[r]&masks[candidate['mapping'][r]]).sum()/max(1,(warped[r]|masks[candidate['mapping'][r]]).sum())) for r in roles}
        audits.append(dict(candidate=index,maskIoU=scores))
        if min(scores.values())>=.65:accepted.append(index)
    # Do not choose a runner-up by score; all role masks must agree absolutely.
    result.update(matches=len(matches),inliers=int(keep.sum()),supportedRoles=support,audits=audits)
    if len(accepted)!=1:return result
    return dict(result,valid=True,reason='registered_full_inventory',accepted=accepted)
