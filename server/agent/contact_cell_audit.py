"""Relation-first audit, without assuming every placement is a bridge."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

SYSTEM = """Image 1 is the desired NEXT assembly, without overlays. Image 2 is
the CURRENT assembly with ONE proposed receiving footprint and four contact rings.
First determine from image 1 which existing part(s) support the newly added top
part. It may sit on ONE support, straddle TWO supports, or sit beside them at the
same level; do not presume it is a bridge. Then judge whether the four highlighted
contacts in image 2 would produce exactly that placement. Compare support identity,
end/side, and occupied area, allowing camera viewpoint changes. The new part is
not yet present in image 2. A correctly highlighted receiving surface should NOT
be rejected because the next part is absent. Reject a cell on the wrong support,
at the wrong end, or covering only one support when the goal spans two. Return
uncertain if occlusion or the reference does not establish the answer. The overlay
is an untrusted hypothesis. Keep each response short and specific."""


class CellAudit(BaseModel):
    model_config = ConfigDict(extra='forbid')
    relation: Literal['on_one_support', 'across_supports', 'same_level_adjacent', 'unknown']
    receiving_supports: str = Field(min_length=1,max_length=90)
    verdict: Literal['supported', 'different', 'uncertain']
    reason: str = Field(min_length=1,max_length=140)
