"""Restricted inverse-demonstration guidance, not mechanical disassembly proof.

All original parts must remain visible. Removed parts must be set aside, not
merely disappear or hover above the stack. No color names or frame schedules.
"""
import cv2
import numpy as np
from perception.instance_correspondence import descriptors, _distance
from perception.reference_contacts import upright_chain, projected_receivers, primitive_ids
from perception.video_reference_selection import quality


def removal_plan(base):
    """Keep source reference indices; derive stable identities through additions."""
    orders = [upright_chain(m) for m in base.masks]
    if any(not order for order in orders):
        raise ValueError('Removal requires visible upright single-column references')
    lineage = [{i: i for i in orders[-1]}]
    targets = []
    for step in range(2, -1, -1):
        transition = base.transitions[step]
        added = transition['added']
        if (not added['valid'] or not transition['support']['valid'] or
                added['instance'] != orders[step+1][0]):
            raise ValueError('Only unambiguous top additions can become removal candidates')
        following = lineage[0]
        targets.append(following[added['instance']])
        previous = {m['before']: following[m['after']] for m in added['matches']}
        if set(previous) != set(orders[step]):
            raise ValueError('Incomplete retained-part lineage')
        lineage.insert(0, previous)
    expected = [[lineage[s][i] for i in orders[s]] for s in range(3, -1, -1)]
    if any(expected[s][0] != targets[s] or expected[s][1:] != expected[s+1] for s in range(3)):
        raise ValueError('Inverse transitions do not preserve the remaining stack')
    parts = descriptors(base.images[-1], base.masks[-1])
    if set(parts) != set(expected[0]):
        raise ValueError('Incomplete reference appearance evidence')
    for i, a in parts.items():
        if any(_distance(a, b) < 1/3 for j, b in parts.items() if i != j):
            raise ValueError('Removal requires distinctive visible part identities')
    return dict(mode='remove', derivation='inverse_assembly_candidate',
        mechanicallyValidated=False, stateCount=4, expectedOrders=expected,
        steps=[dict(action='remove', target=f'part-{target}', referenceInstance=target,
                    beforeReference=3-s, afterReference=2-s,
                    expectedRemaining=[f'part-{i}' for i in expected[s+1]],
                    instruction=f'Remove highlighted part-{target}; set it aside in camera view.')
               for s, target in enumerate(targets)],
        verification='All parts visible; retained projected support chain; removed parts separated laterally; two fresh observations',
        limitation='Single upright stack, distinctive appearances, fixed upright view. No hidden joints, exact stud offsets or force planning.')


def clean_removal_proposals(image, masks):
    """Remove a contaminated duplicate only when its spill has another owner.

    Never drop a disjoint extra mask or fill missing parts. Keep original IDs
    and log pixel coverage, so this cannot silently become count-to-N filtering.
    """
    result = np.asarray(masks, dtype=bool).copy()
    ids = primitive_ids(result)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    dropped = []
    for proposal in ids:
        parent = result[proposal]
        area = int(parent.sum())
        if not area:
            continue
        for core in ids:
            if core == proposal:
                continue
            child = result[core]
            child_area = int(child.sum())
            if not .7*area <= child_area < .95*area:
                continue
            containment = float((child & parent).sum()/child_area)
            spill = parent & ~child
            if containment < .98 or spill.sum() < max(16, .05*area):
                continue
            owners = []
            for other in ids:
                if other in (proposal, core) or not result[other].any():
                    continue
                # The spill owner must be a distinct, independently visible part.
                other_mask = result[other]
                if (other_mask & child).sum() > .1*min(int(other_mask.sum()),child_area):
                    continue
                owned = spill & other_mask
                fraction = float(owned.sum()/spill.sum())
                if fraction < .9:
                    continue
                a = np.median(lab[child][:,1:],axis=0)
                b = np.median(lab[owned][:,1:],axis=0)
                if np.linalg.norm(a-b) > 10:
                    owners.append((other, fraction))
            if len(owners) != 1:
                continue
            owner, fraction = owners[0]
            explained = float((parent & (child | result[owner])).sum()/area)
            if explained < .98:
                continue
            result[proposal] = False
            dropped.append(dict(instance=proposal, core=core, spillOwner=owner,
                                containment=containment, spillCoverage=fraction, explainedFraction=explained,
                                reason='duplicate_with_spill_owned_by_distinct_part'))
            break
    return result, dropped


def visible_identity(reference, image, masks):
    current = descriptors(image, masks)
    if len(current) != len(reference):
        return dict(valid=False, reason='all_original_parts_must_remain_visible',
                    expected=len(reference), observed=len(current))
    if not 1 <= len(reference) <= 8:
        return dict(valid=False, reason='unsupported_identity_count')
    costs = {i:{j:_distance(a,b) for j,b in current.items()} for i,a in reference.items()}
    # Each observation must explain every part exactly once. Local nearest
    # neighbours wrongly reject a newly exposed face when another part already
    # explains its competing candidate. Do not use expected task state to force
    # an assignment; appearance matching remains independent of the layout gate.
    order = sorted(reference, key=lambda i:sum(v<=1 for v in costs[i].values()))
    candidates = []
    def visit(index, used, matches, total):
        if len(candidates) == 2 and total > candidates[-1]['cost']:
            return
        if index == len(order):
            candidates.append(dict(cost=total, matches=matches))
            candidates.sort(key=lambda c:c['cost'])
            del candidates[2:]
            return
        identity = order[index]
        for current_id, distance in sorted(costs[identity].items(), key=lambda item:item[1]):
            if current_id not in used and distance <= 1:
                visit(index+1, used|{current_id}, matches+[dict(reference=identity,current=current_id,distance=distance)], total+distance)
    visit(0, set(), [], 0.)
    margin = candidates[1]['cost']-candidates[0]['cost'] if len(candidates)>1 else None
    if not candidates or margin is not None and margin < 1/3:
        return dict(valid=False, reason='ambiguous_visible_identity', distances=costs,
                    alternativeMargin=margin, candidates=candidates)
    return dict(valid=True, **candidates[0], alternativeMargin=margin,
                method='bounded_global_appearance_bijection', distances=costs)


def layout_evidence(masks, ordered, removed):
    active = np.zeros_like(masks, dtype=bool)
    active[ordered] = masks[ordered]
    if upright_chain(active) != ordered:
        return dict(valid=False, reason='retained_order_or_alignment_changed')
    contacts = []
    for upper, lower in zip(ordered, ordered[1:]):
        evidence = projected_receivers(active, upper)
        if not evidence['valid'] or [r['instance'] for r in evidence['receivers']] != [lower]:
            return dict(valid=False, reason='retained_projected_contact_missing', upper=upper, lower=lower)
        contacts.append(dict(upper=upper, lower=lower, reachPixels=evidence['reachPixels']))
    union = np.any(active, axis=0)
    ys, xs = np.where(union)
    distance = cv2.distanceTransform((~union).astype(np.uint8), cv2.DIST_L2, 5)
    minimum_gap = max(4., .04*float(np.sqrt(union.sum())))
    detached = []
    for instance in removed:
        ry, rx = np.where(masks[instance])
        gap = float(distance[masks[instance]].min())
        overlap = min(xs.max(), rx.max())-max(xs.min(), rx.min())+1
        # Vertical disappearance/lifting is not a stable set-aside observation.
        if gap < minimum_gap or overlap >= .25*min(np.ptp(xs)+1, np.ptp(rx)+1):
            return dict(valid=False, reason='removed_part_not_clearly_set_aside', instance=instance, gapPixels=gap)
        detached.append(dict(instance=instance, gapPixels=gap))
    return dict(valid=True, retainedContacts=contacts, separated=detached, minimumGapPixels=minimum_gap)


class RemovalProtocol:
    def __init__(self, root):
        from agent.lego_live import Protocol
        base = Protocol(root)
        self.id, self.manifest = base.id, base.manifest
        self.mode = 'remove'
        self.plan = removal_plan(base)
        if self.manifest.get('removalPlan') != self.plan:
            raise ValueError('Removal plan differs from frozen evidence')
        if self.manifest.get('instructions') != [s['instruction'] for s in self.plan['steps']]:
            raise ValueError('Removal instructions differ from derived actions')
        self.reference = descriptors(base.images[-1], base.masks[-1])

    def analyze(self, image, masks, hands):
        q = quality(image, list(masks), list(hands))
        if not q['eligible']:
            return dict(state=-1, visibility='occluded', reason='hand_or_missing_assembly', quality=q)
        masks, cleanup = clean_removal_proposals(image, masks)
        identity = visible_identity(self.reference, image, masks)
        identity['proposalCleanup'] = cleanup
        if not identity['valid']:
            return dict(state=-1, visibility='uncertain', reason=identity['reason'], identity=identity, quality=q)
        mapping = {m['reference']: m['current'] for m in identity['matches']}
        candidates, rejected = [], []
        for state, expected in enumerate(self.plan['expectedOrders']):
            layout = layout_evidence(masks, [mapping[i] for i in expected],
                                     [mapping[i] for i in self.reference if i not in expected])
            (candidates if layout['valid'] else rejected).append(dict(state=state, layout=layout))
        if len(candidates) != 1:
            return dict(state=-1, visibility='uncertain', reason='nonunique_removal_layout',
                        candidates=candidates, rejected=rejected, identity=identity, quality=q)
        return dict(state=candidates[0]['state'], visibility='clear', reason='visible_removal_layout',
                    identity=identity, layout=candidates[0]['layout'], quality=q)

    def contact(self, state, image, masks):
        if state not in (0, 1, 2):
            return dict(allowed=False, reason='no_next_removal')
        analysis = self.analyze(image, masks, [])
        return self._contact_from_analysis(state, masks, analysis)

    def analyze_with_contact(self, image, masks, hands):
        # The evidence and geometry are produced together from this frame only.
        # Do not accept cached/client-supplied analysis or bypass hand screening.
        analysis = self.analyze(image, masks, hands)
        return analysis, self._contact_from_analysis(analysis['state'], masks, analysis)

    def _contact_from_analysis(self, state, masks, analysis):
        if state not in (0, 1, 2):
            return dict(allowed=False, reason='no_next_removal')
        if analysis['state'] != state:
            return dict(allowed=False, reason='removal_target_not_verified')
        target = self.plan['steps'][state]['referenceInstance']
        current = next(m['current'] for m in analysis['identity']['matches'] if m['reference'] == target)
        ys, xs = np.where(masks[current])
        polygon = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32)).reshape(-1, 2).tolist()
        return dict(allowed=True, reason='visible_next_removal_target', action='remove', target=f'part-{target}',
                    geometry=dict(kind='remove_object', polygon=polygon, centers=[], instance=current,
                                  regionLabel='REMOVE THIS PIECE', coordinateSpace='input_image_pixels_top_left'))
