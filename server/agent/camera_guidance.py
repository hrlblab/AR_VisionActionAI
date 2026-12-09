"""Frame-bound Unity presentation adapter; never upgrades perception authority."""
from guidance_contract import make_guidance


def detection_guidance(masks, session_id, protocol_id, frame_id, sha, width, height):
    """Raw SAM inspection cues, never protocol targets or persistent identities."""
    import cv2
    import numpy as np
    packets=[]
    for index, mask in enumerate(masks):
        y,x=np.where(mask)
        if len(x)<16:continue
        hull=cv2.convexHull(np.column_stack((x,y)).astype(np.int32)).reshape(-1,2)
        packet=make_guidance(session_id,protocol_id,frame_id,frame_id,None,'',
            'inspect_identity',f'SAM candidate {index} / not a task target',hull.tolist(),width,height,
            'raw_sam_detection_only')
        packet.update(imageSha256=sha,purpose='inspection',taskTargetVerified=False,
                      canAdvanceStep=False,requiresUserConfirmation=True)
        if packet['visible']:packets.append(packet)
    return packets


def protocol_info(protocol):
    import hashlib
    import json
    manifest = getattr(protocol, 'manifest', {})
    plan = getattr(protocol, 'plan', {})
    instructions = manifest.get('instructions') or [s['instruction'] for s in plan.get('steps', [])]
    count = getattr(protocol, 'state_count', len(instructions) + 1 if instructions else 4)
    family=hashlib.sha256(json.dumps(manifest.get('files') or {'protocol':protocol.id},sort_keys=True).encode()).hexdigest()
    return dict(protocolId=protocol.id, familyId=family, mode=getattr(protocol, 'mode', 'assemble'),
                stateCount=count, instructions=instructions,
                scope=manifest.get('scope', plan.get('limitation', 'Experimental visual verification only.')),
                completionAllowed=False,protocolRotation=getattr(protocol,'rotation_audit',None))


def attach_guidance(result, protocol):
    info = protocol_info(protocol)
    state = result.get('state')
    instructions = info['instructions']
    instruction = (instructions[state] if type(state) is int and 0 <= state < len(instructions)
                   else 'Show the initial reference state.' if state is None
                   else 'Final visual state observed. Physical completion is not verified.')
    contact = result.get('contact', {})
    gate = result.get('gate', {})
    geometry = result.get('indicator')
    allowed = bool(geometry and gate.get('eligible') and contact.get('allowed') and not result.get('error'))
    geometry = geometry if allowed else {}
    reason = result.get('error') or (gate.get('freshnessReason') if not gate.get('fresh') else None)
    if not reason and not gate.get('eligible') and gate.get('reason') in ('awaiting_repeat_observation','state_jump_or_regression'):
        reason = gate['reason']
    reason = reason or contact.get('reason') or result.get('analysis', {}).get('reason') or gate.get('reason') or 'waiting_for_evidence'
    packet = make_guidance(result['sessionId'], protocol.id, result['sourceFrameId'], result['sourceFrameId'],
                           state, instruction, 'remove_object' if info['mode'] == 'remove' else 'contact_surface',
                           geometry.get('regionLabel', 'REMOVE THIS PIECE' if info['mode'] == 'remove' else 'PROPOSED CONTACT'),
                           geometry.get('polygon'), result['width'], result['height'], reason)
    packet.update(imageSha256=result['sourceSha256'], purpose='operation', taskTargetVerified=False,
                  canAdvanceStep=False, requiresUserConfirmation=True)
    if contact.get('purpose') == 'proposal':
        packet.update(purpose='proposal',kind=geometry.get('kind','propose_pickup' if info['mode']=='assemble' else 'propose_remove'))
    packet['projectionType']=geometry.get('projectionType','')
    packet['semanticFrameId']=result.get('semanticFrameId',result['sourceFrameId'])
    packet['geometrySource']='current_camera_local_tracking' if result.get('trackingOnly') else 'current_camera_perception'
    rotation=result.get('analysis',{}).get('protocolRotation',{})
    packet['orientationConfirmationRequired']=rotation.get('requiresTaskConfirmation',False)
    result['protocolRotation']=rotation
    packet['studCenters']=[dict(x=float(x)/result['width'],y=float(y)/result['height']) for x,y in geometry.get('studCenters',[])]
    hints = {
        'awaiting_repeat_observation': 'Hold still for a second clear observation.',
        'state_jump_or_regression': 'Restore the initial layout, then perform one step at a time. Restart guidance after resetting.',
        'incomplete_or_extra_inventory': 'Keep every protocol piece visible, including loose pieces. Remove unrelated blocks and uncover hidden pieces.',
        'invalid_reference_inventory': 'Reference segmentation is incomplete. This protocol needs review.',
        'no_appearance_bijection': 'Pieces do not match the reference appearance. Check the protocol, lighting and camera view.',
        'no_unique_projected_stage': 'Cannot resolve the layout. Separate loose pieces from the assembly and show a similar camera angle.',
        'ambiguous_projected_target': 'More than one piece could be the next target. No highlight is safe yet.',
        'relevant_part_hand_occluded': 'Move your hands away so all task pieces are visible.',
        'target_truncated': 'Move the next piece fully inside the camera view.',
        'target_fragmented': 'The next piece has an incomplete mask. Uncover it and hold still.',
        'inference_expired': 'Response arrived too late. No stale overlay is displayed.',
        'same_frame_next_piece_proposal': 'Outlined piece is the proposed next piece. This is not an exact attachment location.',
        'initial_visual_layout_only': 'Terminal visual layout observed; physical completion is not verified.',
        'placement_view_confirmation_required': 'Receiving studs found; two reference-compatible ends may remain. Confirm the intended region on the frozen camera image. This is an orientation choice, NOT camera calibration. No end is selected automatically.',
    }
    result.update(guidance=packet, instruction=instruction, stateCount=info['stateCount'],
                  userHint=hints.get(reason, reason))
    projected=result.get('analysis',{}).get('projected',{})
    if reason=='incomplete_or_extra_inventory':
        result['userHint']=f"Matched inventory: {projected.get('observed','?')}/{projected.get('expected','?')}. "+result['userHint']
    if reason.startswith('placement_') and reason!='placement_view_confirmation_required':
        result['userHint']='Installation position unresolved. Show the receiving blocks clearly from a reference-like view. No pickup box is used as a destination. ('+reason+')'
    if reason in ('placement_receiver_matches_missing','placement_receiver_texture_missing'):
        receivers=result.get('analysis',{}).get('placement',{}).get('receiverRegistration',[])
        detail='; '.join(f"receiver {r['current']}: {r.get('matches',0)}/8 feature matches" for r in receivers)
        result['userHint']=('Step recognized; installation position NOT localized. The receiving block cannot be matched '
            'between the demonstration and this camera view. This is not a rendering or timeout error.'+
            (' '+detail+'.' if detail else '')+' Capture a diagnostic frame for view calibration; do not use cyan SAM boxes as placement targets.')
    if reason=='receiver_registered_2d_goal':
        result['userHint']='Green ghost = approximate 2D reference placement. Check studs and depth yourself; not a calibrated 3D pose.'
    if reason=='current_stud_surface_target':
        result['userHint']='Green rings mark CURRENT receiving studs selected from the demonstration. Confirm alignment; no physical engagement is verified.'
    if reason=='current_stud_topology_target':
        result['userHint']='Green rings mark current studs: the target region is uniquely supported by lattice symmetries and available assembled-neighbor evidence. This is a 2D proposal, not verified mechanical engagement.'
    if reason=='camera_local_2d_tracking':
        result['userHint']='Current-frame 2D tracking of the last admitted target; not a new task-state or hand-segmentation verdict. Occlusion/change or expiry forces perception again. No step completion.'
    if reason in ('placement_context_incomplete','placement_context_conflict','placement_context_target_blocked'):
        result['userHint']='Neighbor evidence is incomplete, inconsistent, or the target is obstructed. Uncover the receiving studs and already assembled neighbors; use a clearer view. No region is selected. ('+reason+')'
    if reason.startswith('rotation_'):
        result['userHint']={
            'rotation_protocol_incomplete':'Whole-protocol rotation is not yet certified: later attachment geometry or orientation constraints are missing. This needs protocol evidence, NOT camera calibration or another region click.',
            'rotation_bound_surface_target':'Equivalent whole-plan orientation is locked for this session. Green rings locate the next measured contact surface; physical engagement is not verified.',
            'rotation_bound_target_relocalization_failed':'The chosen whole-plan direction is retained, but its next surface cannot be re-localized. Uncover the receiver. No alternate end will be selected automatically.',
            'rotation_task_orientation_matters':'The protocol has a non-equivalent orientation constraint. Resolve the task orientation before guidance; a single-region click cannot approve the whole plan.',
            'rotation_registration_incomplete':'Whole-plan geometry is available, but a measured registration for every contact plane is missing. No bottom-plane projection is used for an elevated surface.',
        }.get(reason,'Whole-plan orientation held: '+reason+'. No direction change or physical completion is inferred.')
    if reason=='current_independent_receiving_plane':
        result['userHint']='Green rings = current contact studs; outline = full next-part footprint, including overhang. This receiving layer is fitted independently, NOT projected from the base. Check physical alignment.'
    if reason.startswith('plane_'):
        result['userHint']='Receiving-plane guidance held: '+reason+'. Keep loose pieces separated, uncover the receiving studs, and show installed parts clearly. No hidden studs or step completion are invented.'
    return result
