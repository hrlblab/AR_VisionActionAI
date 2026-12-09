"""Exact quarter-turn equivalence of complete, role-labelled assembly plans.

Coordinates are integer stud/height cells, not image pixels. This proves only
equivalence of the supplied plan, never that a photograph has that structure.
"""
import hashlib
import json
from copy import deepcopy


def rotate(points, turn, center):
    out = []
    for x, y, z in points:
        x, y = 2*x-center[0], 2*y-center[1]
        for _ in range(turn % 4):
            x, y = -y, x
        x, y = x+center[0], y+center[1]
        if x % 2 or y % 2:
            return None
        out.append((x//2, y//2, z))
    return sorted(out)


def _cells(value):
    if (not isinstance(value, list) or not value or len(value) > 4096 or
            any(not isinstance(p, list) or len(p) != 3 or
                any(type(v) is not int or abs(v) > 1024 for v in p) for p in value) or
            len(set(map(tuple, value))) != len(value)):
        raise ValueError('Expected unique bounded integer xyz cells')
    return sorted(map(tuple, value))


class RotationPlan:
    """A conservative, explicit C4 model; no inferred freedom or role swapping."""
    def __init__(self, data, recipe):
        if not recipe.usable:
            raise ValueError('A complete usable recipe is required')
        if set(data) != {'schema', 'parts', 'steps', 'center2', 'orientationPolicy', 'fixedParts'}:
            raise ValueError('Incomplete or unknown rotation-plan fields')
        if data['schema'] != 'assembly-rotation-v1':
            raise ValueError('Unknown rotation-plan schema')
        if data['orientationPolicy'] not in ('object_relative', 'fixed'):
            raise ValueError('Explicit orientation policy required')
        center = data['center2']
        if not isinstance(center, list) or len(center) != 2 or any(type(v) is not int or abs(v)>2048 for v in center):
            raise ValueError('Invalid doubled rotation center')
        if not isinstance(data['parts'], dict) or set(data['parts']) != {p.id for p in recipe.parts}:
            raise ValueError('Geometry must cover every role, including initial parts')
        self.parts = {k: _cells(v) for k, v in data['parts'].items()}
        occupied = [p for cells in self.parts.values() for p in cells]
        if len(set(occupied)) != len(occupied):
            raise ValueError('Overlapping part volumes')
        self.steps = []
        if not isinstance(data['steps'], list) or len(data['steps']) != len(recipe.steps):
            raise ValueError('Geometry must cover the whole protocol')
        for spec, step in zip(data['steps'], recipe.steps):
            if (set(spec) != {'targetId', 'contacts'} or spec['targetId'] != step.targetId or
                    not isinstance(spec['contacts'], dict) or set(spec['contacts']) != set(step.receiverIds)):
                raise ValueError('Contact roles/order differ from recipe')
            contacts = {r: _cells(v) for r, v in spec['contacts'].items()}
            target = set(self.parts[step.targetId])
            for receiver, cells in contacts.items():
                support = set(self.parts[receiver])
                if any((x,y,z) not in target or (x,y,z-1) not in support for x,y,z in cells):
                    raise ValueError('Contact must join target bottom to the named support')
            # Missing/extra vertical joints can change the task, so require all of them.
            actual = {r: sorted((x,y,z) for x,y,z in target if (x,y,z-1) in set(self.parts[r]))
                      for r in recipe.initialParts + [s['targetId'] for s in self.steps]}
            if {r:v for r,v in actual.items() if v} != contacts:
                raise ValueError('Incomplete attachment topology')
            self.steps.append(dict(targetId=step.targetId, contacts=contacts))
        fixed = data['fixedParts']
        if (not isinstance(fixed,list) or any(not isinstance(k,str) for k in fixed) or
                len(set(fixed)) != len(fixed) or not set(fixed) <= set(self.parts)):
            raise ValueError('Invalid external fixed-part constraints')
        self.center, self.fixed = center, fixed
        self.initial = list(recipe.initialParts)
        self.policy = data['orientationPolicy']
        self.id = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def variant(self, turn):
        if type(turn) is not int or turn not in range(4):
            raise ValueError('Only proper quarter turns are supported, not reflections')
        parts = {k: rotate(v,turn,self.center) for k,v in self.parts.items()}
        if any(v is None for v in parts.values()):
            return None
        return dict(parts=parts, steps=[dict(targetId=s['targetId'], contacts={
            r: rotate(c,turn,self.center) for r,c in s['contacts'].items()}) for s in self.steps])

    def classify(self, turn, stage=0):
        if type(stage) is not int or not 0 <= stage <= len(self.steps):
            raise ValueError('Invalid assembly-prefix stage')
        variant = self.variant(turn)
        if variant is None:
            return dict(equivalent=False, reason='rotation_leaves_stud_lattice')
        if turn and self.policy == 'fixed':
            return dict(equivalent=False, reason='external_orientation_constraint')
        for role in self.fixed:
            if variant['parts'][role] != self.parts[role]:
                return dict(equivalent=False, reason='external_fixed_part', role=role)
        # The executed prefix cannot be rotated independently of the rest.
        for role in self.initial + [s['targetId'] for s in self.steps[:stage]]:
            if variant['parts'][role] != self.parts[role]:
                return dict(equivalent=False, reason='existing_structure_would_move', role=role)
        return dict(equivalent=True, reason='whole_protocol_proper_rotation', planId=self.id,
                    turn=turn, stage=stage, allStepsTransformed=True, physicalCompletion=False)

    def equivalent_turns(self, stage=0):
        return [t for t in range(4) if self.classify(t,stage)['equivalent']]

    def compare(self, parts, steps, stage=0):
        """Reject locally rotated/mirrored variants even if their first cell fits."""
        if set(parts)!=set(self.parts):
            return dict(status='different',reason='part_roles_differ')
        normalized={k:_cells([list(p) for p in v]) for k,v in parts.items()}
        normalized_steps=[]
        for step in steps:
            normalized_steps.append(dict(targetId=step['targetId'],contacts={
                k:_cells([list(p) for p in v]) for k,v in step['contacts'].items()}))
        for turn in self.equivalent_turns(stage):
            variant=self.variant(turn)
            if variant['parts']==normalized and variant['steps']==normalized_steps:
                return dict(status='equivalent',turn=turn,allStepsTransformed=True,planId=self.id)
        return dict(status='different',reason='no_single_admissible_rotation_for_entire_protocol')


class ProtocolOrientation:
    """One immutable branch per session. Re-localization may never reselect it."""
    def __init__(self):
        self.binding = None

    def bind(self, protocol_id, plan, turn, stage=0):
        if self.binding is not None:
            if (self.binding['protocolId'], self.binding['planId'], self.binding['turn']) != (protocol_id,plan.id,turn):
                raise ValueError('Orientation is locked; restart the session to change the plan')
            return deepcopy(self.binding)
        proof = plan.classify(turn,stage)
        if not proof['equivalent']:
            raise ValueError(proof['reason'])
        self.binding = dict(protocolId=protocol_id, planId=plan.id, turn=turn,
                            selectedAtStage=stage, proof=proof, variant=plan.variant(turn))
        return deepcopy(self.binding)

    def step(self, protocol_id, plan_id, stage, mode='assemble'):
        b=self.binding
        if not b or (b['protocolId'],b['planId']) != (protocol_id,plan_id):
            raise ValueError('Missing or changed whole-protocol binding')
        if mode not in ('assemble','remove') or type(stage) is not int or not 0<=stage<=len(b['variant']['steps']):
            raise ValueError('Invalid stage/mode')
        index=stage if mode=='assemble' else stage-1
        return deepcopy(b['variant']['steps'][index]) if 0<=index<len(b['variant']['steps']) else None
