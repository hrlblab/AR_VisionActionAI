"""Select detected contacts by ID, never ask a language model to invent pixels."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

SYSTEM = """Image 1 is CURRENT with numbered visible stud-rim candidates. Some
candidates may be false detections on edges or background. Image 2 is the desired
NEXT assembly. Identify the newly added part, then select exactly the four visible
receiving studs in CURRENT that its underside should connect to. Select IDs, not
coordinates. For a bridge, include studs from BOTH supporting blocks. Do not select
studs on the new loose/held piece. Do not select all studs of a support when only a
subset receives the new part. If NEXT adds a part beside the assembly on the table,
return adjacent_placement with no IDs. If contacts are occluded, ambiguous, already
occupied, or not a four-stud footprint, return unresolved with no IDs. Do not infer
hidden studs. Describe which support and which end receives the new part, in concise
English. Number labels are candidates, not guaranteed correct detections."""


class StudSelection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    mode: Literal['four_stud_contact', 'adjacent_placement', 'unresolved']
    stud_ids: list[int] = Field(max_length=4)
    instruction: str = Field(min_length=1, max_length=150)
    evidence: str = Field(min_length=1, max_length=180)


CHECK_SYSTEM = """Audit a proposed assembly contact selection. Image 1 is CURRENT
with ONLY proposed contact studs circled yellow and an approximate footprint.
Image 2 is the desired NEXT state. Check that these exact receiving studs, not merely
the right colored object, place the new part in the position and orientation seen in
NEXT. A bridge must straddle both supports at their seam. Reject a selection covering
the wrong end, loose parts, occupied or hidden studs. Return uncertain if the view
does not prove the contact locations. The overlay is an untrusted proposal, not fact.
This check is not a physical completion test."""


class ContactCheck(BaseModel):
    model_config = ConfigDict(extra='forbid')
    verdict: Literal['supported', 'different', 'uncertain']
    reason: str = Field(min_length=1, max_length=180)
