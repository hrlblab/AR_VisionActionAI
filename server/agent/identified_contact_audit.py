"""Audit an explicitly segmented added part rather than guessing the transition."""
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field

SYSTEM = """Image 1 is the desired NEXT assembly. The cyan rectangle identifies
the NEW PART to add, not its support. Image 2 isolates that same new part for
identification. Image 3 is CURRENT with a proposed four-stud contact cell.
Describe the NEW PART in the cyan box first. In the NEXT assembly, how many
distinct existing bricks directly receive the UNDERSIDE of that boxed new part?
Count only direct receiving supports, not other bricks lower in the assembly.
Use 0 for adjacent table placement or unknown. Then decide whether the four
highlighted studs in CURRENT are exactly where the boxed part should go to match
NEXT. Distinguish the added part from the other colored parts. Reject wrong end,
wrong supporting brick, or a cell on only one support when the part spans two.
The current frame is expected to lack the new part. If uncertain, abstain.
The highlighted polygon is only a hypothesis, never ground truth."""


class IdentifiedAudit(BaseModel):
    model_config=ConfigDict(extra='forbid')
    added_part: str=Field(min_length=1,max_length=70)
    receiver_count: int=Field(ge=0,le=2)
    verdict: Literal['supported','different','uncertain']
    reason: str=Field(min_length=1,max_length=150)


def unique_approved(audits, receiver_counts, chosen):
    """No proposal when an alternative is supported OR uncertain/malformed."""
    selected=audits.get(chosen,{}).get('parsed',{})
    if (selected.get('verdict')!='supported' or
            selected.get('receiver_count',0)!=receiver_counts.get(chosen) or
            selected.get('receiver_count',0)==0):
        return False
    return all(i==chosen or a.get('parsed',{}).get('verdict')=='different'
               for i,a in audits.items())
