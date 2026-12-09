"""Visible background corridors supplement, but never prove, physical separation."""
import cv2
import numpy as np


def background_corridor(image, masks, first, second, hands=None, *, background_modes=False):
    """Audit the closest gap, not a handpicked region away from a possible contact.

    A positive result means a clear projected gap with locally background-like
    chroma. Depth, occluded connections, and physical disengagement stay unknown.
    """
    result=dict(valid=False,reason='unresolved_background_gap',physicalSeparationVerified=False)
    a,b=masks[first],masks[second]
    if not a.any() or not b.any() or (a & b).any():
        return dict(result,reason='empty_or_overlapping_masks')
    distance=cv2.distanceTransform((~b).astype(np.uint8),cv2.DIST_L2,5)
    ay,ax=np.where(a)
    index=int(np.argmin(distance[a]))
    start=np.array([ax[index],ay[index]])
    by,bx=np.where(b)
    index=int(np.argmin((bx-start[0])**2+(by-start[1])**2))
    end=np.array([bx[index],by[index]])
    length=float(np.linalg.norm(end-start))
    result.update(gapPixels=length,start=start.tolist(),end=end.tolist())
    if length<6:return dict(result,reason='gap_too_narrow_to_audit')
    points=np.unique(np.rint(np.linspace(start,end,max(3,int(length)+1))[2:-2]).astype(int),axis=0)
    if len(points)<3:return dict(result,reason='insufficient_gap_samples')
    occupied=np.any(masks,axis=0)
    if hands is not None and len(hands):occupied |= np.any(hands,axis=0)
    occupied=cv2.dilate(occupied.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    if occupied[points[:,1],points[:,0]].any():
        return dict(result,reason='gap_occluded_or_crossed')
    padding=max(12,round(length*2))
    low=np.maximum(np.minimum(start,end)-padding,0)
    high=np.minimum(np.maximum(start,end)+padding+1,[image.shape[1],image.shape[0]])
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB).astype(float)
    background=lab[low[1]:high[1],low[0]:high[0],1:][~occupied[low[1]:high[1],low[0]:high[0]]]
    if len(background)<32:return dict(result,reason='insufficient_local_background')
    center=np.median(background,axis=0)
    dispersion=float(np.median(np.linalg.norm(background-center,axis=1)))
    if dispersion>10 and not background_modes:return dict(result,reason='heterogeneous_local_background')
    samples=lab[points[:,1],points[:,0],1:]
    like_background=float(np.mean(np.linalg.norm(samples-center,axis=1)<=10))
    if background_modes:
        # A shadowed/textured surface can contain several chroma modes. Require
        # each gap sample to have substantial support elsewhere in the local
        # background, rather than match a single median. Exclude the gap itself.
        elsewhere=~occupied[low[1]:high[1],low[0]:high[0]].copy()
        for x,y in points:elsewhere[max(0,y-low[1]-2):y-low[1]+3,max(0,x-low[0]-2):x-low[0]+3]=False
        background=lab[low[1]:high[1],low[0]:high[0],1:][elsewhere]
        if len(background)<64:return dict(result,reason='insufficient_independent_background')
        background=background[::max(1,len(background)//4096)]
        support=np.array([np.mean(np.linalg.norm(background-s,axis=1)<=10) for s in samples])
        like_background=float(np.mean(support>=.05))
        result.update(backgroundModel='local_chroma_modes',minimumModeSupport=float(support.min()))
    appearances=[np.median(lab[mask][:,1:],axis=0) for mask in (a,b)]
    distinct_from_parts=float(np.mean(np.logical_and(*[np.linalg.norm(samples-c,axis=1)>=18 for c in appearances])))
    result.update(backgroundFraction=like_background,distinctFraction=distinct_from_parts,
                  backgroundChroma=center.tolist(),backgroundDispersion=dispersion,sampleCount=len(points))
    if like_background<.9 or distinct_from_parts<.9:
        return dict(result,reason='gap_not_distinct_background')
    return dict(result,valid=True,reason='visible_background_corridor')
