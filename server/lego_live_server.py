"""Loopback API for video/webcam LEGO verification; independent of chat sessions."""
import asyncio
import base64
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from agent.lego_live import load_protocol, LiveSession, TTL, decode_image, unpack_group
from agent.camera_guidance import protocol_info, attach_guidance, detection_guidance


class Frame(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    frameId: int = Field(ge=0)
    captureSeconds: float = Field(ge=0)
    imageBase64: str = Field(max_length=2_000_000)


class CalibrationChoice(BaseModel):
    model_config=ConfigDict(extra='forbid')
    token: str=Field(min_length=1,max_length=64)
    candidateId: int=Field(ge=0,le=63)


def create_app(protocol=None, segment=None, journal=None, shared_lock=None, ttl_seconds=TTL, diagnostic_capture_root=None, camera_tracking=False):
    LiveSession(ttl_seconds=ttl_seconds)
    sessions = {}
    session_seen = {}
    lock = shared_lock if shared_lock is not None else asyncio.Lock()
    async def remote(payload):
        response = await app.state.sam_client.post(os.getenv('LEGO_SAM_URL', 'http://127.0.0.1:8004')+'/segment', json=payload)
        response.raise_for_status()
        return response.json()
    @asynccontextmanager
    async def lifespan(app):
        if app.state.protocol is None:
            app.state.protocol = load_protocol(os.environ['LEGO_PROTOCOL_DIR'])
        async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
            app.state.sam_client = client
            yield
    app = FastAPI(title='VisionLanguageProtocol Online Geometry', lifespan=lifespan)
    app.state.protocol = protocol
    app.state.diagnostics = dict(frameCount=0,visibleCount=0,reasons={},last=None,recent=[])
    @app.get('/diagnostics')
    async def diagnostics():
        return app.state.diagnostics
    async def status():
        root=Path(__file__).parent
        from agent.lego_live import digest
        files=['lego_live_server.py','agent/lego_live.py','agent/lego_removal.py','agent/placement_agent.py',
               'perception/instance_correspondence.py','perception/reference_contacts.py',
               'perception/stud_geometry.py','perception/contact_cells.py','perception/video_reference_selection.py',
               'perception/sam3.py','sam3_worker.py']
        return dict(status='ready', protocolId=app.state.protocol.id, busy=lock.locked(),
                    stateCount=getattr(app.state.protocol, 'state_count', 4),
                    mode=getattr(app.state.protocol, 'mode', 'assemble'),
                    onlineVlm=False, authority='SAM + frozen protocol + restricted geometry', ttlSeconds=ttl_seconds,
                    coordinateSpace='input_image_pixels_top_left',codeHashes={name:digest(root/name) for name in files})
    app.get('/health')(status)

    @app.get('/protocol')
    async def describe_protocol():
        return protocol_info(app.state.protocol)

    @app.post('/sessions')
    async def start():
        for old in list(sessions):
            if time.monotonic() - session_seen[old] > 60:
                sessions.pop(old, None)
                session_seen.pop(old, None)
        if len(sessions) >= 32:
            raise HTTPException(429, 'Session limit; delete an old session')
        sid = uuid.uuid4().hex
        count = getattr(app.state.protocol, 'state_count', 4)
        sessions[sid] = LiveSession(state_count=count, ttl_seconds=ttl_seconds)
        if camera_tracking:
            from perception.camera_cue_tracking import CameraCueTracker
            sessions[sid].camera_tracker=CameraCueTracker(ttl_seconds)
        session_seen[sid] = time.monotonic()
        return dict(sessionId=sid, protocolId=app.state.protocol.id,
                    stateCount=count,
                    mode=getattr(app.state.protocol, 'mode', 'assemble'))

    @app.delete('/sessions/{sid}')
    async def stop(sid: str):
        sessions.pop(sid, None)
        session_seen.pop(sid, None)
        return dict(stopped=True)

    @app.post('/sessions/{sid}/calibration')
    async def calibrate(sid:str,choice:CalibrationChoice):
        if sid not in sessions:raise HTTPException(404,'Unknown session')
        if lock.locked():raise HTTPException(429,'A frame is still being processed')
        async with lock:
            session=sessions[sid]
            if session.plan_binding.protocol_id is not None:
                raise HTTPException(409,'Whole-protocol orientation is locked; restart guidance to change it')
            try:
                result=session.view_calibration.choose(choice.token,choice.candidateId,session.last_id,
                    app.state.protocol.id,session.gate.state)
            except ValueError as exc:raise HTTPException(409,str(exc)) from exc
            session.gate.candidate=None;session.gate.hits=0
            if camera_tracking:session.camera_tracker.clear()
            session_seen[sid]=time.monotonic()
            return result

    @app.post('/sessions/{sid}/frames')
    async def frame(sid: str, request: Frame):
        if sid not in sessions:
            raise HTTPException(404, 'Unknown session')
        if lock.locked():
            raise HTTPException(429, 'Busy; drop this frame and send the latest later')
        async with lock:
            started = time.monotonic()
            session = sessions[sid]
            session_seen[sid] = time.monotonic()
            try:
                image, sha = decode_image(request.imageBase64)
                session.reserve(request.frameId, request.captureSeconds)
            except (ValueError, OSError) as exc:
                raise HTTPException(400, str(exc)) from exc
            session.view_calibration.pending=None
            session.plan_binding.discard_pending()
            if camera_tracking:
                try:
                    tracked=await asyncio.to_thread(session.camera_tracker.follow,image,request.captureSeconds,session.gate.state)
                except Exception:
                    tracked=None;session.camera_tracker.clear()
                if sessions.get(sid) is not session:raise HTTPException(409,'Session stopped during tracking')
                if tracked:
                    p=app.state.protocol
                    result=dict(sessionId=sid,protocolId=p.id,sourceFrameId=request.frameId,sourceSha256=sha,
                        width=image.shape[1],height=image.shape[0],captureSeconds=request.captureSeconds,
                        processingMs=(time.monotonic()-started)*1000,ttlSeconds=tracked['ttlSeconds'],
                        state=session.gate.state,contact=tracked['contact'],indicator=tracked['contact']['geometry'],
                        gate=dict(eligible=True,fresh=True,reason='geometry_track_only'),
                        analysis=dict(state=session.gate.state,reason='camera_local_2d_tracking',registration=tracked['registration']),
                        trackingOnly=True,semanticFrameId=tracked['semanticFrameId'],semanticAgeMs=tracked['semanticAgeMs'],
                        completionAllowed=False,onlineVlm=False,calibration=None,detections=[],rawCandidateCount=0,handCandidateCount=0)
                    attach_guidance(result,p)
                    record_result(sid,result,image)
                    return result
                session.camera_tracker.clear()
            try:
                masks=hands=None
                sam_started = time.monotonic()
                response = await (segment or remote)(dict(imageBase64=request.imageBase64, frameId=request.frameId,
                    prompts=['toy building block', 'hand'], includeMasks=True))
                sam_finished = time.monotonic()
                groups = response['groups']
                if (response.get('sourceSha256') != sha or response.get('frameId') != request.frameId or
                        response.get('provenance') != 'sam3_estimate' or len(groups) != 2 or
                        [g['prompt'] for g in groups] != ['toy building block', 'hand']):
                    raise ValueError('SAM evidence mismatch')
                masks, hands = [unpack_group(g, image.shape) for g in groups]
                p = app.state.protocol
                detections=detection_guidance(masks,sid,p.id,request.frameId,sha,image.shape[1],image.shape[0])
                # Build geometry before committing state, so TTL still includes
                # all computation. Removal can reuse same-frame analysis safely.
                if hasattr(p, 'analyze_with_contact'):
                    kwargs=dict(surface_overrides=session.view_calibration.overrides) if getattr(p,'supports_view_calibration',False) else {}
                    if getattr(p,'supports_rotation_binding',False):kwargs['plan_binding']=session.plan_binding
                    analysis, candidate = await asyncio.to_thread(p.analyze_with_contact, image, masks, hands,**kwargs)
                    contact = candidate if session.would_confirm(analysis) else {}
                else:
                    analysis = await asyncio.to_thread(p.analyze, image, masks, hands)
                    contact = (await asyncio.to_thread(p.contact, analysis['state'], image, masks)
                               if session.would_confirm(analysis) else {})
                elapsed = time.monotonic() - started
                if sessions.get(sid) is not session:
                    raise HTTPException(409, 'Session stopped while inference was running')
                gate = session.finish(request.frameId, analysis, elapsed)
                session.view_calibration.pending=None
                calibration=(session.view_calibration.offer(analysis,image,masks,request.frameId,sha,p.id)
                    if gate['eligible'] else None)
                allow = bool(gate['eligible'] and contact.get('allowed'))
                if allow:session.plan_binding.commit()
                else:session.plan_binding.discard_pending()
                result = dict(sessionId=sid, protocolId=p.id, sourceFrameId=request.frameId, sourceSha256=sha,
                              captureSeconds=request.captureSeconds, processingMs=elapsed*1000,
                              timing=dict(samRoundTripMs=(sam_finished-sam_started)*1000,
                                          samWorkerMs=response.get('latencyMs'),
                                          geometryMs=(time.monotonic()-sam_finished)*1000),
                              ttlSeconds=ttl_seconds, width=image.shape[1], height=image.shape[0],
                              state=gate['confirmedVisualState'], analysis=analysis, gate=gate, contact=contact,
                              mode=getattr(p, 'mode', 'assemble'),
                              indicator=contact.get('geometry') if allow else None,
                              completionAllowed=False, onlineVlm=False,
                              calibration=calibration,
                              detections=detections, rawCandidateCount=len(masks), handCandidateCount=len(hands))
            except HTTPException:
                raise
            except Exception as exc:
                session.view_calibration.pending=None
                session.plan_binding.discard_pending()
                session.gate.update(None, request.frameId)
                result = dict(sessionId=sid, sourceFrameId=request.frameId, sourceSha256=sha,
                              processingMs=(time.monotonic()-started)*1000, state=session.gate.state,
                              indicator=None, error=f'{type(exc).__name__}: {exc}', completionAllowed=False)
            result.setdefault('protocolId', app.state.protocol.id)
            result.setdefault('width', image.shape[1])
            result.setdefault('height', image.shape[0])
            result.setdefault('ttlSeconds', ttl_seconds)
            result.setdefault('detections', [])
            result.setdefault('rawCandidateCount', 0)
            result.setdefault('handCandidateCount', 0)
            attach_guidance(result, app.state.protocol)
            if camera_tracking:
                try:session.camera_tracker.seed(image,result,started)
                except Exception:session.camera_tracker.clear()
            if diagnostic_capture_root and masks is not None and hands is not None:
                from perception.camera_diagnostic_capture import capture_once
                try:
                    saved=capture_once(diagnostic_capture_root,request,result,masks,hands)
                    if saved:result['diagnosticCapture']=saved
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    result['diagnosticCaptureError']=str(exc)
            record_result(sid,result,image)
            return result
    def record_result(sid,result,image):
        metrics=app.state.diagnostics
        metrics['frameCount']+=1
        metrics['visibleCount']+=int(result['guidance']['visible'])
        reason=result['guidance']['reason']
        metrics['reasons'][reason]=metrics['reasons'].get(reason,0)+1
        metrics['last']=dict(sessionId=sid,receivedUtc=time.time(),frameId=result['sourceFrameId'],
            width=image.shape[1],height=image.shape[0],state=result.get('state'),reason=reason,
            rawCandidateCount=result['rawCandidateCount'],handCandidateCount=result['handCandidateCount'],
            visible=result['guidance']['visible'],processingMs=result['processingMs'],
            trackingOnly=result.get('trackingOnly',False),semanticFrameId=result.get('semanticFrameId'),
            analysis=result.get('analysis'),gate=result.get('gate'))
        metrics['recent'].append({k:v for k,v in metrics['last'].items() if k not in ('analysis','gate')})
        metrics['recent']=metrics['recent'][-30:]
        if journal:
            with Path(journal).open('a', encoding='utf-8') as stream:stream.write(json.dumps(result)+'\n')
    return app


app = create_app(journal=os.getenv('LEGO_LIVE_JOURNAL'))
