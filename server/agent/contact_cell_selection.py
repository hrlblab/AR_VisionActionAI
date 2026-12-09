from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

SYSTEM = """Compare CURRENT (image 1) with desired NEXT (image 2). Image 3 shows
alternative numbered contact cells on the SAME CURRENT image. Choose the one cell
where the added part's underside must go. Select the entire contact CELL ID, not
stud IDs. Inspect vertical layering and the support's visible side walls in NEXT.
A smaller part may cover ONLY A SUBSET of a larger support's studs; other exposed
studs do NOT mean the parts are beside each other. If the new part instead rests
on the table, beside the support, return adjacent_placement and cell_id=-1.
If depth/layering is ambiguous, return unresolved rather than assume attachment. If attached on top,
select only the receiving cell that will be covered. Compare the position along
the supports, not just color. If it spans a seam, the chosen cell must span that
same seam. If no candidate matches, return unresolved and -1. Never force a choice.
The yellow overlays are competing hypotheses, not ground truth. Use short English."""


class CellSelection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    mode: Literal['contact_cell', 'adjacent_placement', 'unresolved']
    cell_id: int = Field(ge=-1, le=63)
    reason: str = Field(min_length=1, max_length=180)
