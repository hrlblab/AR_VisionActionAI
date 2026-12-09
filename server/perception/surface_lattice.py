"""Observed rectangular stud lattices and symmetry-aware contact candidates.

No screen direction is treated as physical identity. All supported symmetries
are returned for relational disambiguation or explicit view confirmation.
"""
from functools import lru_cache
import cv2
import numpy as np
from perception.stud_geometry import detect_studs,contact_geometry
from perception.contact_cells import enumerate_cells


def fit_lattice(studs,mask):
    if not 6<=len(studs)<=20:return dict(valid=False,reason='lattice_rim_count')
    points=np.float32([s['center'] for s in studs]);hypotheses=[]
    for cell in enumerate_cells(studs,mask.shape):
        quad=cv2.convexHull(np.float32(cell['centers'])).reshape(4,2)
        basis=cv2.getPerspectiveTransform(quad,np.float32([[0,0],[1,0],[1,1],[0,1]]))
        coords=cv2.perspectiveTransform(points[None],basis)[0]
        rounded=np.rint(coords).astype(int)
        keep=np.linalg.norm(coords-rounded,axis=1)<.16
        ids=np.where(keep)[0]
        if len(ids)<6 or len(ids)<.7*len(studs):continue
        integer=rounded[keep];integer-=integer.min(axis=0)
        cols,rows=(integer.max(axis=0)+1).tolist()
        if not 2<=cols<=8 or not 2<=rows<=8 or cols*rows!=len(ids):continue
        if len(set(map(tuple,integer)))!=len(ids):continue
        matrix,_=cv2.findHomography(integer.astype(np.float32),points[keep],0)
        if matrix is None:continue
        fitted=cv2.perspectiveTransform(integer.astype(np.float32)[None],matrix)[0]
        pitch=min(np.linalg.norm(a-b) for i,a in enumerate(points[keep]) for b in points[keep][i+1:])
        error=np.linalg.norm(fitted-points[keep],axis=1)
        if error.max()>max(1.5,pitch*.1):continue
        boundary=np.float32([[[-.5,-.5],[cols-.5,-.5],[cols-.5,rows-.5],[-.5,rows-.5]]])
        polygon=cv2.perspectiveTransform(boundary,matrix)[0]
        h,w=mask.shape
        if (not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon)
                or (polygon<0).any() or (polygon>=[w,h]).any()):continue
        region=np.zeros(mask.shape,np.uint8);cv2.fillConvexPoly(region,np.rint(polygon).astype(int),1)
        overlap=np.count_nonzero(region.astype(bool)&mask)/max(1,np.count_nonzero(region))
        if overlap<.8 or not .4<=np.count_nonzero(region)/max(1,mask.sum())<=1.5:continue
        # Each rim is also predicted by a fit that did not observe it.
        loo=[]
        for i in range(len(ids)):
            remaining=np.arange(len(ids))!=i
            m,_=cv2.findHomography(integer[remaining].astype(np.float32),points[keep][remaining],0)
            if m is None:loo.append(float('inf'));continue
            pred=cv2.perspectiveTransform(integer[i:i+1].astype(np.float32)[None],m)[0,0]
            loo.append(float(np.linalg.norm(pred-points[ids[i]])))
        if max(loo)>max(2,pitch*.15):continue
        key=tuple(sorted(ids.tolist()))
        if any(v['key']==key for v in hypotheses):continue
        hypotheses.append(dict(key=key,cols=cols,rows=rows,coordinates=integer.tolist(),
            indices=ids.tolist(),matrix=matrix.tolist(),pitch=float(pitch),rms=float(np.sqrt(np.mean(error**2))),
            leaveOneOutMaxPx=max(loo)))
    if not hypotheses:return dict(valid=False,reason='lattice_not_supported')
    hypotheses.sort(key=lambda v:(-len(v['indices']),v['rms']))
    best=hypotheses[0]
    if any(len(h['indices'])==len(best['indices']) for h in hypotheses[1:]):
        return dict(valid=False,reason='lattice_multiple_point_sets')
    return dict(valid=True,orientationResolved=False,**best)


@lru_cache(maxsize=12)
def _reference(shape,image_bytes,mask_bytes):
    image=np.frombuffer(image_bytes,np.uint8).reshape(shape)
    mask=np.frombuffer(mask_bytes,bool).reshape(shape[:2])
    studs=detect_studs(image,np.array([mask]),multi_contrast=True)
    return studs,fit_lattice(studs,mask)


def contact_candidates(reference,reference_mask,current,current_mask,hands,loose_mask,cell):
    before,rg=_reference(reference.shape,reference.tobytes(),reference_mask.astype(bool).tobytes())
    after=detect_studs(current,np.array([current_mask]),multi_contrast=True)
    cg=fit_lattice(after,current_mask)
    result=dict(valid=False,reason='placement_lattice_unresolved',referenceLattice=rg,currentLattice=cg,candidates=[])
    if not rg['valid'] or not cg['valid']:return result
    centers=np.float32(cell.get('centers',[]))
    if centers.shape!=(4,2) or not np.isfinite(centers).all():return result
    rp=np.float32([before[i]['center'] for i in rg['indices']])
    distances=np.linalg.norm(centers[:,None]-rp[None,:],axis=2);nearest=distances.argmin(axis=1)
    if len(set(nearest))!=4 or distances[np.arange(4),nearest].max()>rg['pitch']*.15:return result
    selected=np.array(rg['coordinates'])[nearest]
    lookup={tuple(q):after[i]['id'] for q,i in zip(cg['coordinates'],cg['indices'])}
    seen=set();candidates=[];hypotheses=[]
    for swap in (False,True):
        coordinates=selected[:,::-1] if swap else selected
        shape=(rg['rows'],rg['cols']) if swap else (rg['cols'],rg['rows'])
        if shape!=(cg['cols'],cg['rows']):continue
        for flip_x in (False,True):
            for flip_y in (False,True):
                q=coordinates.copy()
                if flip_x:q[:,0]=shape[0]-1-q[:,0]
                if flip_y:q[:,1]=shape[1]-1-q[:,1]
                ids=tuple(sorted(lookup[tuple(v)] for v in q))
                symmetry=np.eye(3)
                if swap:symmetry=symmetry[[1,0,2]]
                for axis,flip in enumerate((flip_x,flip_y)):
                    if flip:
                        symmetry[axis]*=-1
                        symmetry[axis,2]=shape[axis]-1
                matrix=np.asarray(cg['matrix'])@symmetry@np.linalg.inv(np.asarray(rg['matrix']))
                # Preserve even blocked cells and duplicate-cell orientations.
                # Visibility filtering must never masquerade as orientation evidence.
                hypotheses.append(dict(studIds=list(ids),referenceToCurrent=matrix.tolist()))
                if ids in seen:continue
                seen.add(ids)
                geom=contact_geometry(after,list(ids),current.shape)
                if not geom['valid']:continue
                region=np.zeros(current.shape[:2],np.uint8);cv2.fillConvexPoly(region,np.rint(geom['polygon']).astype(int),1)
                inside=region.astype(bool)
                if np.count_nonzero(inside&hands)/max(1,inside.sum())>.01:continue
                if np.count_nonzero(inside&loose_mask)/max(1,inside.sum())>.1:continue
                candidates.append(dict(geom,center=np.mean(geom['centers'],axis=0).tolist()))
    # Display order is not an orientation decision. None is selected by default.
    candidates.sort(key=lambda c:(c['center'][0],c['center'][1]))
    result.update(valid=bool(candidates),reason='placement_view_confirmation_required' if candidates else 'placement_lattice_contacts_unavailable',
        candidates=[dict(c,id=i) for i,c in enumerate(candidates)],orientationResolved=False,
        symmetryHypotheses=hypotheses)
    return result
