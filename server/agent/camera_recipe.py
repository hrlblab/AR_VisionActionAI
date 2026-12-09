"""Camera adapter for demo-derived recipes; proposals are not physical proof."""
import json
from pathlib import Path
import cv2
import numpy as np
from agent.next_piece_proposal import CandidateRecipe
from agent.lego_removal import clean_removal_proposals
from perception.projected_recipe_state import infer_projected_stage
from perception.video_reference_selection import hand_proximity
from perception.assembly_projection import project_destination


class CameraRecipeProtocol:
    supports_view_calibration=True
    supports_rotation_binding=True
    def __init__(self, root, mode=None):
        from agent.lego_live import digest
        root=Path(root).resolve(); self.manifest=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
        if self.manifest.get('schema')!='camera-recipe-v1': raise ValueError('Unsupported recipe schema')
        required={'recipe.json','reference.jpg','reference.npz'}
        if not required <= set(self.manifest.get('files',{})): raise ValueError('Incomplete reference binding')
        for name, expected in self.manifest['files'].items():
            path=(root/name).resolve()
            if path.parent!=root or digest(path)!=expected: raise ValueError('Reference evidence changed')
        self.recipe=CandidateRecipe.model_validate_json((root/'recipe.json').read_text(encoding='utf-8'))
        if not self.recipe.usable: raise ValueError('Unusable model draft requires review')
        self.mode=mode or self.manifest['mode']
        if self.mode not in ('assemble','remove'): raise ValueError('Unsupported mode')
        self.state_count=len(self.recipe.steps)+1
        self.id=digest(root/'protocol.json')
        if mode is not None:
            import hashlib
            self.id=hashlib.sha256((self.id+':'+mode).encode()).hexdigest()
        self.reference=cv2.imread(str(root/'reference.jpg'))
        with np.load(root/'reference.npz',allow_pickle=False) as arrays:self.masks=arrays['masks'].copy()
        if self.reference is None or self.masks.dtype!=bool or self.masks.ndim!=3 or self.masks.shape[1:]!=self.reference.shape[:2]:
            raise ValueError('Invalid reference image/masks')
        if any(p.finalCandidate>=len(self.masks) or not self.masks[p.finalCandidate].any() for p in self.recipe.parts):
            raise ValueError('Unknown reference instance')
        self.surfaces={}
        for key,spec in self.manifest.get('placementSurfaces',{}).items():
            if key not in {s.targetId for s in self.recipe.steps}:raise ValueError('Unknown surface step')
            names=[spec.get(k) for k in ('image','masks','evidence')]
            if any(n not in self.manifest['files'] for n in names):raise ValueError('Unbound surface evidence')
            evidence=json.loads((root/spec['evidence']).read_text(encoding='utf-8'))
            from agent.demonstrated_planes import validate_surface_review
            reviewed_surface=validate_surface_review(root,self.manifest,key,spec,evidence)
            human_approved=False
            if spec.get('approval'):
                if spec['approval'] not in self.manifest['files']:raise ValueError('Unbound user review')
                review=json.loads((root/spec['approval']).read_text(encoding='utf-8'))
                if review.get('schema')!='surface-target-review-v1' or not evidence.get('jobHash') or review.get('jobsSha256')!=evidence['jobHash']:
                    raise ValueError('Review input mismatch')
                matches=[v for v in review.get('jobs',[]) if v.get('targetId')==key]
                human_approved=(len(matches)==1 and matches[0].get('cellId')==spec['cell'].get('id') and matches[0].get('decision')=='approve')
            if not reviewed_surface and not human_approved and (evidence.get('accepted') is not True or evidence.get('audit',{}).get('parsed',{}).get('verdict')!='supported'):
                raise ValueError('Surface lacks accepted model review')
            if spec['cell']!=evidence.get('cell'):raise ValueError('Surface geometry differs from model selection')
            choice=evidence.get('selection',{}).get('parsed',{})
            if not reviewed_surface and (choice.get('mode')!='contact_cell' or choice.get('cell_id')!=spec['cell'].get('id')):
                raise ValueError('Surface selection identity differs')
            img=cv2.imread(str(root/spec['image']))
            with np.load(root/spec['masks'],allow_pickle=False) as z:ms=z['masks'].copy()
            if img is None or ms.ndim!=3 or ms.dtype!=bool or ms.shape[1:]!=img.shape[:2]:raise ValueError('Invalid surface masks')
            expected=next(s.receiverIds for s in self.recipe.steps if s.targetId==key)
            if set(spec['receiverInstances'])!=set(expected) or any(type(v) is not int or not 0<=v<len(ms) for v in spec['receiverInstances'].values()):
                raise ValueError('Invalid surface receivers')
            self.surfaces[key]=(img,ms,spec)
        from agent.rotation_guidance import load_rotation_plan,prepare_plane
        self.rotation_plan,self.rotation_audit=load_rotation_plan(root,self.manifest,self.recipe)
        from agent.demonstrated_planes import validate_program
        self.plane_program=validate_program(root,self.manifest,self.rotation_plan,self.surfaces,self.recipe,self.reference,self.masks)
        self.rotation_plane=None
        if self.plane_program:
            self.rotation_audit.update(cameraReady=True,reason='independent_receiving_planes_ready',
                                      reviewSource='assistant_visual_review',automaticReconstruction=False,planeEvidence=self.plane_program)
        elif self.rotation_plan:
            self.rotation_plane,plane_audit=prepare_plane(self.rotation_plan,self.surfaces,self.recipe,
                                                        self.manifest.get('rotationFrame'))
            self.rotation_audit.update(cameraReady=self.rotation_plane is not None,**plane_audit)
        self.manifest['instructions']=([s.instruction for s in self.recipe.steps] if self.mode=='assemble' else
            ['Remove '+next(p.description for p in self.recipe.parts if p.id==s.targetId)+'. Set it aside in view.' for s in reversed(self.recipe.steps)])
        from perception.lattice_context import reference_context
        from perception.receiving_surface_clearance import reference_topologies
        self.clearance_templates=reference_topologies(self.recipe,self.surfaces)
        self.surface_contexts={}
        if self.mode=='assemble':
            for stage,step in enumerate(self.recipe.steps):
                if step.targetId not in self.surfaces or len(step.receiverIds)!=1:continue
                ci,cm,cs=self.surfaces[step.targetId];receiver=step.receiverIds[0]
                self.surface_contexts[step.targetId]=reference_context(self.recipe,stage,receiver,
                    self.reference,self.masks,ci,cm,cs['receiverInstances'][receiver])

    def analyze_with_contact(self, image, masks, hands, *, surface_overrides=None, plan_binding=None):
        masks, cleanup=clean_removal_proposals(image,masks)
        if self.plane_program and self.mode=='assemble':
            from agent.demonstrated_planes import analyze
            analysis,contact=analyze(self,image,masks,hands,plan_binding)
            analysis['cleanup']=cleanup
            return analysis,contact
        from perception.receiving_surface_clearance import observe_clearance
        clearance=observe_clearance(self.clearance_templates if self.mode=='assemble' else {},image,masks,hands)
        projected=infer_projected_stage(self.recipe,self.reference,self.masks,image,masks,
            hands=hands,visible_gaps=True,mode=self.mode,background_modes=True,registered_identity=True,
            receiver_clearance=clearance['clearReceivers'])
        state=-1
        if projected['valid']:
            stage=projected['stage'];state=stage if self.mode=='assemble' else len(self.recipe.steps)-stage
        analysis=dict(state=state,visibility='clear' if projected['valid'] else 'uncertain',
            reason=projected['reason'],projected=projected,cleanup=cleanup,surfaceClearance=clearance,physicalCompletion=False)
        analysis['protocolRotation']=dict(self.rotation_audit)
        contact=dict(allowed=False,reason=projected['reason'])
        candidate=projected.get('candidate',-1)
        if not projected['valid']:return analysis,contact
        hand=np.any(hands,axis=0) if len(hands) else np.zeros(image.shape[:2],bool)
        # Any occluded assembly member can invalidate the stage, even if the loose target is clear.
        for item in {i for m in projected['candidates'] for i in m['mapping'].values()}:
            if hand_proximity(masks[item],hand)[0]>.01:
                analysis.update(state=-1,visibility='occluded',reason='relevant_part_hand_occluded')
                return analysis,dict(allowed=False,reason='relevant_part_hand_occluded')
        if candidate<0:return analysis,contact
        part=next(p for p in self.recipe.parts if p.id==projected['targetId'])
        if self.mode=='assemble':
            step=self.recipe.next_target(projected['stage'],'assemble')
            rotation_locked=False
            if self.rotation_plan is not None:
                if self.rotation_plane is None or plan_binding is None:
                    return analysis,dict(allowed=False,reason='rotation_registration_incomplete')
                rotation=plan_binding.resolve(self,image,masks,hand,projected,self.rotation_plan,self.rotation_plane)
                analysis['protocolRotation']=rotation
                if rotation['status'] not in ('equivalent','bound'):
                    return analysis,dict(allowed=False,reason=rotation['reason'])
                surface_overrides=(plan_binding.pending[3] if plan_binding.pending else plan_binding.overrides)
                rotation_locked=True
            pairs=[]
            for receiver in step.receiverIds:
                alternatives={m['mapping'][receiver] for m in projected['candidates']}
                if len(alternatives)!=1:return analysis,dict(allowed=False,reason='placement_receiver_ambiguous')
                ref=next(p.finalCandidate for p in self.recipe.parts if p.id==receiver)
                pairs.append((ref,next(iter(alternatives))))
            surface=(surface_overrides or {}).get(part.id) or self.surfaces.get(part.id)
            if surface:
                ref_image,ref_masks,spec=surface
                surface_pairs=[(spec['receiverInstances'][r],next(iter({m['mapping'][r] for m in projected['candidates']}))) for r in step.receiverIds]
                projection=project_destination(ref_image,ref_masks,image,masks,hands,-1,surface_pairs,candidate,surface=spec['cell'])
            else:
                projection=project_destination(self.reference,self.masks,image,masks,hands,part.finalCandidate,pairs,candidate)
            analysis['placement']=projection
            if not projection['valid']:
                if rotation_locked:
                    # Never fall back to an independently chosen canonical end.
                    return analysis,dict(allowed=False,reason='rotation_bound_target_relocalization_failed',target=part.id)
                # A symmetry-aware lattice can locate candidate regions without
                # pretending that textureless ends have unique physical IDs.
                canonical=self.surfaces.get(part.id)
                if canonical and len(step.receiverIds)==1 and projection['reason'] in (
                        'placement_receiver_matches_missing','placement_receiver_texture_missing',
                        'placement_registration_inconsistent','placement_receiver_support_too_local'):
                    from perception.surface_lattice import contact_candidates
                    ci,cm,cs=canonical;receiver=step.receiverIds[0]
                    current=next(iter({m['mapping'][receiver] for m in projected['candidates']}))
                    lattice=contact_candidates(ci,cm[cs['receiverInstances'][receiver]],image,masks[current],hand,masks[candidate],cs['cell'])
                    analysis['placement']['lattice']=lattice
                    if lattice['valid']:
                        from perception.lattice_context import observe_context,resolve_context,reference_context
                        if part.id not in self.surface_contexts:
                            self.surface_contexts[part.id]=reference_context(self.recipe,projected['stage'],receiver,
                                self.reference,self.masks,ci,cm,cs['receiverInstances'][receiver])
                        context=observe_context(self.surface_contexts[part.id],projected,image,masks)
                        resolution=resolve_context(lattice,context)
                        analysis['placement']['topologyResolution']=resolution
                        if resolution['resolved']:
                            cell=resolution['selected']
                            return analysis,dict(allowed=True,reason=resolution['reason'],target=part.id,purpose='proposal',
                                geometry=dict(polygon=cell['polygon'],kind='propose_place',
                                    projectionType='observed_stud_contact',studCenters=cell['centers'],
                                    regionLabel='ALIGN THESE STUDS / '+part.description))
                        if resolution['reason'] in ('placement_context_incomplete','placement_context_conflict','placement_context_target_blocked'):
                            return analysis,dict(allowed=False,reason=resolution['reason'],target=part.id)
                        if self.rotation_plan is None:
                            analysis['protocolRotation'].update(missingSurfaces=[s.targetId for s in self.recipe.steps
                                                                               if s.targetId not in self.surfaces])
                            return analysis,dict(allowed=False,reason='rotation_protocol_incomplete',target=part.id)
                return analysis,dict(allowed=False,reason=projection['reason'],target=part.id)
            if rotation_locked:
                consistency=plan_binding.validate_prefix(self.recipe,projected,projection,masks)
                analysis['protocolRotation']['prefixConsistency']=consistency
                if not consistency['valid']:
                    return analysis,dict(allowed=False,reason=consistency['reason'],target=part.id)
            return analysis,dict(allowed=True,reason='rotation_bound_surface_target' if rotation_locked else projection['reason'],target=part.id,purpose='proposal',
                geometry=dict(polygon=projection['polygon'],kind='propose_place',
                    projectionType=projection['projectionType'],studCenters=projection.get('studCenters',[]),
                    regionLabel=('ALIGN THESE STUDS / ' if surface else 'PLACE HERE / 2D reference / ')+part.description))
        mask=masks[candidate]
        if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
            return analysis,dict(allowed=False,reason='target_truncated')
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if len(contours)!=1:return analysis,dict(allowed=False,reason='target_fragmented')
        polygon=cv2.convexHull(contours[0]).reshape(-1,2).tolist()
        return analysis,dict(allowed=True,reason='same_frame_next_piece_proposal',target=part.id,
            purpose='proposal',geometry=dict(polygon=polygon,kind='propose_pickup' if self.mode=='assemble' else 'propose_remove',
                regionLabel=('PICK UP / ' if self.mode=='assemble' else 'REMOVE / ')+part.description))
