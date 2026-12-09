"""Image-conditioned placement proposals with explicit, conservative progression."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

VERSION = "image-conditioned-placement-v2"
PLAN_SYSTEM = """You receive four ordered photographs of successive assembly states S0,S1,S2,S3.
Infer the three visible assembly transitions from the photographs, not from prior knowledge.
For each adjacent pair describe the added/moved object and its placement relative to existing
objects. Distinguish side-by-side placement from actual mechanical attachment. Do not claim
hidden connections, exact dimensions or stud offsets that cannot be seen. Use concise English.
If a transition is unclear say so. Output only the requested JSON."""
PAIR_PLAN_SYSTEM = """Compare the BEFORE and AFTER assembly photographs. Describe only the
visible change, with a concise instruction for reproducing AFTER from BEFORE. Identify the
added part, its destination, and which existing pieces support it. Inspect both sides of any
seam: a bridge can span multiple supports rather than sit only on one. Side-by-side adjacency
is not attachment. Do not invent unseen connections or dimensions. Use concise English JSON."""
LOCATE_SYSTEM = """Locate the main group of assembled toy building blocks in this image.
Return a tight bounding box enclosing the whole visible assembled group, not just one block.
Exclude hands, held loose pieces, bottles, tabletop and unrelated objects. Coordinates are
integers normalized to 0..1000, top-left origin, box=[left,top,right,bottom]. If the assembled
group cannot be identified, return found=false and [0,0,0,0]. Output only JSON."""
OBSERVE_SYSTEM = """You receive four ordered reference assembly photographs S0,S1,S2,S3, then
one CURRENT camera image. Compare CURRENT to the references by visible assembly structure,
relative position and contacts, NOT merely color count. A loose or hand-held part does not
count as attached. Ignore differences in camera viewpoint and unrelated background objects.
Return the best supported matching reference state, or -1 when ambiguous, occluded, or different.
Match what is visible now; whether the task was reset or how the scene was reached is irrelevant.
Use visibility=occluded if a hand hides the relevant contact; do not infer through the hand.
If CURRENT clearly matches S0,S1 or S2, propose the receiving contact/placement region for the
NEXT transition in CURRENT image coordinates, not reference coordinates. Return a convex
four-corner perimeter polygon (clockwise or counterclockwise), normalized 0..1000 with top-left
origin. For adjacent placement use an approximate placement region, not a fictitious connection.
Give an anchor bounding box around the existing stable assembly in CURRENT, excluding hands
and loose parts. If the destination cannot be localized, leave target empty and kind=unresolved.
Never invent coordinates to satisfy the schema. S3 has no next target. Describe visible evidence
and uncertainty briefly. Model matching is only a hypothesis, not proof of physical correctness.
Output only JSON. No timing, previous predictions or filename labels are provided."""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Transition(Strict):
    instruction: str = Field(min_length=1, max_length=95)
    evidence: str = Field(min_length=1, max_length=180)


class AssemblyLocation(Strict):
    found: bool
    box: list[int] = Field(min_length=4,max_length=4)

    @model_validator(mode="after")
    def validate_box(self):
        x0,y0,x1,y1=self.box
        if any(not 0<=v<=1000 for v in self.box) or (self.found and (x1-x0<20 or y1-y0<20)):
            raise ValueError("Invalid assembly box")
        return self


class ImagePlan(Strict):
    transitions: list[Transition] = Field(min_length=3, max_length=3)


class Point(Strict):
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)


class PlacementObservation(Strict):
    state: int = Field(ge=-1, le=3)
    visibility: Literal["clear", "occluded", "uncertain"]
    evidence: str = Field(min_length=1, max_length=200)
    kind: Literal["contact_surface", "placement_region", "unresolved"]
    target: list[Point] = Field(max_length=4)
    anchor: list[int] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def validate_geometry(self):
        if any(not 0 <= v <= 1000 for v in self.anchor):
            raise ValueError("Anchor must use normalized coordinates")
        if self.target:
            if len(self.target) != 4 or self.kind == "unresolved" or self.state not in (0,1,2) or self.visibility != "clear":
                raise ValueError("Target requires a clear nonfinal state and four corners")
            p = [(v.x,v.y) for v in self.target]
            cross = []
            for i in range(4):
                a,b,c = p[i],p[(i+1)%4],p[(i+2)%4]
                cross.append((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]))
            area = abs(sum(p[i][0]*p[(i+1)%4][1]-p[(i+1)%4][0]*p[i][1] for i in range(4)))/2
            if not (all(v>0 for v in cross) or all(v<0 for v in cross)) or area < 200:
                raise ValueError("Target must be a nondegenerate convex perimeter")
            x0,y0,x1,y1 = self.anchor
            if x1-x0 < 20 or y1-y0 < 20:
                raise ValueError("Target requires a usable existing-assembly anchor")
        # An empty target is a localization failure, not a reason to discard an
        # otherwise valid state observation. It never permits a spatial overlay.
        return self


class StepGate:
    """Two independent sampled observations; no timestamps, schedules or color rules.

    Sequential transitions only. Uncertainty hides guidance without advancing.
    A final visual match is not an automatic physical-completion authorization.
    """
    def __init__(self, required=2, state_count=4):
        if type(required) is not int or required < 2:
            raise ValueError("At least two observations are required")
        if type(state_count) is not int or not 2 <= state_count <= 64:
            raise ValueError("Expected 2 to 64 protocol states")
        self.state_count = state_count
        self.final_state = state_count - 1
        self.required, self.state, self.candidate, self.hits = required, None, None, 0
        self.last_frame = -1

    def update(self, observation, frame):
        if frame <= self.last_frame:
            return self.result(False,"duplicate_or_out_of_order")
        self.last_frame = frame
        if observation is None or observation.visibility != "clear":
            self.candidate, self.hits = None, 0
            return self.result(False,"uncertain_observation")
        state = observation.state
        if type(state) is not int or state >= self.state_count:
            self.candidate, self.hits = None, 0
            return self.result(False,"state_out_of_range")
        if state < 0:
            self.candidate, self.hits = None, 0
            return self.result(False,"uncertain_observation")
        allowed = state == 0 if self.state is None else state in (self.state,self.state+1)
        if not allowed:
            self.candidate,self.hits = None,0
            return self.result(False,"state_jump_or_regression")
        if self.candidate == state:
            self.hits += 1
        else:
            self.candidate,self.hits = state,1
        if self.hits < self.required:
            return self.result(False,"awaiting_repeat_observation")
        self.state = state
        return self.result(bool(observation.target) and state < self.final_state,"stable_visual_match")

    def result(self, allow, reason):
        return dict(confirmedVisualState=self.state, allowProposal=allow, reason=reason,
                    finalVisualMatch=self.state == self.final_state, completionAllowed=False)
