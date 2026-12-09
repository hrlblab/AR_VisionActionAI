"""Receiver registration with optional current-stud re-grounding; not calibrated 3D."""
import cv2
import numpy as np


def project_destination(reference, reference_masks, image, masks, hands, target, receiver_pairs, loose_target, *, surface=None):
    result=dict(valid=False,reason='placement_registration_unresolved',projectionType='reference_silhouette_2d',
                physicalCompletion=False,exactStudPlacement=False)
    if not receiver_pairs or len(set(a for a,b in receiver_pairs))!=len(receiver_pairs) or len(set(b for a,b in receiver_pairs))!=len(receiver_pairs):
        return dict(result,reason='placement_receiver_ambiguous')
    if (surface is None and not 0<=target<len(reference_masks)) or not 0<=loose_target<len(masks):
        return dict(result,reason='placement_instance_missing')
    if any(not 0<=a<len(reference_masks) or not 0<=b<len(masks) or b==loose_target for a,b in receiver_pairs):
        return dict(result,reason='placement_receiver_missing')
    hand=np.any(hands,axis=0) if len(hands) else np.zeros(image.shape[:2],bool)
    source=[];destination=[];groups=[];receiver_diagnostics=[]
    result['receiverRegistration']=receiver_diagnostics
    sift=cv2.SIFT_create(nfeatures=500,contrastThreshold=.025)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    gray_ref=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    for group,(a,b) in enumerate(receiver_pairs):
        rm,cm=reference_masks[a],masks[b]
        if min(int(rm.sum()),int(cm.sum()))<64:return dict(result,reason='placement_receiver_too_small')
        if (cm&hand).sum()/cm.sum()>.01:return dict(result,reason='placement_receiver_occluded')
        if cm[0].any() or cm[-1].any() or cm[:,0].any() or cm[:,-1].any():
            return dict(result,reason='placement_receiver_truncated')
        # Erode to exclude table edges; all matches must belong to this receiver.
        rk,rd=sift.detectAndCompute(gray_ref,cv2.erode(rm.astype('uint8')*255,np.ones((3,3),np.uint8)))
        ck,cd=sift.detectAndCompute(gray,cv2.erode(cm.astype('uint8')*255,np.ones((3,3),np.uint8)))
        diagnostic=dict(reference=a,current=b,referenceFeatures=len(rk),currentFeatures=len(ck),method='mutual_sift')
        receiver_diagnostics.append(diagnostic)
        pairs=[]
        if rd is not None and cd is not None and min(len(rd),len(cd))>=8:
            forward=matcher.knnMatch(rd,cd,k=2);backward=matcher.knnMatch(cd,rd,k=2)
            reverse={p.queryIdx:p.trainIdx for pair in backward if len(pair)==2 for p,q in [pair] if p.distance<.7*q.distance}
            pairs=[p for pair in forward if len(pair)==2 for p,q in [pair] if p.distance<.7*q.distance and reverse.get(p.trainIdx)==p.queryIdx]
        diagnostic['matches']=len(pairs)
        src=[rk[p.queryIdx].pt for p in pairs];dst=[ck[p.trainIdx].pt for p in pairs]
        if len(src)<8:
            return dict(result,reason='placement_receiver_texture_missing' if not len(rk) or not len(ck) else 'placement_receiver_matches_missing')
        source.extend(src);destination.extend(dst);groups.extend([group]*len(src))
    source=np.float32(source);destination=np.float32(destination);groups=np.array(groups)
    matrix,inside=cv2.findHomography(source,destination,cv2.RANSAC,2.5,maxIters=2000,confidence=.995)
    if matrix is None or inside is None or not np.isfinite(matrix).all():return result
    keep=inside.ravel().astype(bool)
    if keep.sum()<8 or keep.mean()<.7:return dict(result,reason='placement_registration_inconsistent')
    for group,(a,b) in enumerate(receiver_pairs):
        support=keep&(groups==group)
        if support.sum()<6:return dict(result,reason='placement_receiver_support_missing')
        for pts,mask in ((source[support],reference_masks[a]),(destination[support],masks[b])):
            if cv2.contourArea(cv2.convexHull(pts))/mask.sum()<.15:
                return dict(result,reason='placement_receiver_support_too_local')
        warped=cv2.warpPerspective(reference_masks[a].astype('uint8'),matrix,
            (image.shape[1],image.shape[0]),flags=cv2.INTER_NEAREST).astype(bool)
        if warped.sum()<32 or (warped&masks[b]).sum()/warped.sum()<.7:
            return dict(result,reason='placement_receiver_mask_disagreement')
    if surface is None:
        y,x=np.where(reference_masks[target])
        if len(x)<16:return dict(result,reason='placement_reference_target_missing')
        hull=cv2.convexHull(np.column_stack((x,y)).astype(np.float32)).reshape(-1,2)
    else:
        hull=np.asarray(surface.get('polygon'),dtype=np.float32)
        centers=np.asarray(surface.get('centers'),dtype=np.float32)
        if (hull.shape!=(4,2) or centers.shape!=(4,2) or not np.isfinite(hull).all()
                or not np.isfinite(centers).all() or not cv2.isContourConvex(hull) or cv2.contourArea(hull)<4):
            return dict(result,reason='placement_surface_template_invalid')
        result['projectionType']='observed_stud_contact'
    homogeneous=np.column_stack((hull,np.ones(len(hull))))@matrix.T
    if not (np.all(homogeneous[:,2]>1e-6) or np.all(homogeneous[:,2]<-1e-6)):
        return dict(result,reason='placement_projection_horizon')
    polygon=cv2.perspectiveTransform(hull[None],matrix)[0]
    h,w=image.shape[:2]
    if (not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon)
            or np.any(polygon<1) or np.any(polygon[:,0]>=w-1) or np.any(polygon[:,1]>=h-1)):
        return dict(result,reason='placement_projection_outside_frame')
    area=cv2.contourArea(polygon);ref_area=cv2.contourArea(hull)
    if not .1<=area/max(1,ref_area)<=9:return dict(result,reason='placement_projection_scale_unreliable')
    stud_evidence={}
    if surface is not None:
        # Registration predicts an association only. The delivered geometry is
        # reconstructed from the CURRENT visible studs, not warped old pixels.
        from perception.stud_geometry import detect_studs,contact_geometry
        observed=[s for s in detect_studs(image,masks,multi_contrast=True) if s['instance'] in {b for a,b in receiver_pairs}]
        if len(observed)<4:return dict(result,reason='placement_current_studs_missing')
        predicted=cv2.perspectiveTransform(centers[None],matrix)[0]
        points=np.float32([s['center'] for s in observed])
        distances=np.linalg.norm(predicted[:,None,:]-points[None,:,:],axis=2)
        nearest=distances.argmin(axis=1)
        pitch=min(np.linalg.norm(a-b) for i,a in enumerate(predicted) for b in predicted[i+1:])
        result['studAssociation']=dict(predictedCenters=predicted.tolist(),observedCenters=points.tolist(),
            nearestResiduals=distances[np.arange(4),nearest].tolist(),maximumResidualPx=max(2.5,float(pitch)*.18))
        if len(set(nearest))!=4 or distances[np.arange(4),nearest].max()>max(2.5,pitch*.18):
            return dict(result,reason='placement_current_studs_disagree')
        owners={observed[i]['instance'] for i in nearest}
        if owners!={b for a,b in receiver_pairs}:return dict(result,reason='placement_current_support_mismatch')
        geometry=contact_geometry(observed,[observed[i]['id'] for i in nearest],image.shape)
        if not geometry['valid']:return dict(result,reason='placement_current_cell_invalid')
        polygon=np.float32(geometry['polygon'])
        stud_evidence=dict(studCenters=geometry['centers'],studIds=geometry['studIds'],
            studResidualPx=float(distances[np.arange(4),nearest].max()))
    receiver=np.any(masks[[b for a,b in receiver_pairs]],axis=0)
    ry,rx=np.where(receiver);pad=max(8,round(.75*max(np.ptp(rx),np.ptp(ry))))
    if (polygon[:,0].min()<rx.min()-pad or polygon[:,0].max()>rx.max()+pad or
            polygon[:,1].min()<ry.min()-pad or polygon[:,1].max()>ry.max()+pad):
        return dict(result,reason='placement_extrapolation_too_far')
    region=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(region,np.rint(polygon).astype(np.int32),1);region=region.astype(bool)
    if (region&hand).sum()/max(1,region.sum())>.01:return dict(result,reason='placement_destination_occluded')
    if (region&masks[loose_target]).sum()/max(1,region.sum())>.1:
        return dict(result,reason='placement_overlaps_loose_target')
    residual=np.linalg.norm(cv2.perspectiveTransform(source[None],matrix)[0]-destination,axis=1)[keep]
    return dict(result,valid=True,reason='current_stud_surface_target' if surface is not None else 'receiver_registered_2d_goal',polygon=polygon.tolist(),
                referenceToCurrent=matrix.tolist(),
                inliers=int(keep.sum()),matches=len(keep),medianResidualPx=float(np.median(residual)),**stud_evidence)
