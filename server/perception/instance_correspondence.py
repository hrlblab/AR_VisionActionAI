"""Conservative partial bijections for visible, upright single-column assemblies.

Lab chroma reduces brightness sensitivity, but is not illumination invariant.
The explicit fragment budget is a segmentation assumption, not an object count.
"""
from itertools import combinations
import cv2
import numpy as np
from perception.reference_contacts import added_instance, appearance, appearance_masks, primitive_ids, upright_chain


def descriptors(image, masks):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clean = appearance_masks(masks)
    return {i: dict(chroma=np.median(lab[clean[i]][:, 1:], axis=0).astype(float),
                    hue=np.array(appearance(image, clean[i])),
                    area=int(clean[i].sum()))
            for i in primitive_ids(masks) if clean[i].sum() >= 16}


def _distance(a, b):
    chroma = float(np.linalg.norm(a['chroma'] - b['chroma'])) / 18
    if min(np.linalg.norm(a['hue']), np.linalg.norm(b['hue'])) < 100:
        return chroma
    cosine = np.dot(a['hue'], b['hue']) / (np.linalg.norm(a['hue']) * np.linalg.norm(b['hue']))
    hue = float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))) / 12
    return min(chroma, hue)


def correspond(before_image, before_masks, after_image, after_masks, *, addition):
    """Match all prior parts, allowing one novel part and tiny local fragments.

    Search subsets rather than greedily choosing the most changed color. Order
    is only used when both selected sets form an unambiguous upright chain.
    """
    old = descriptors(before_image, before_masks)
    new = descriptors(after_image, after_masks)
    order = upright_chain(before_masks)
    if not order:
        return dict(valid=False, reason='unsupported_before_layout')
    if set(order) != set(old) or not 1 <= len(old) <= 8 or len(new) > 12:
        return dict(valid=False, reason='unsupported_or_incomplete_before_chain')
    if len(new) < len(old) + int(addition):
        return dict(valid=False, reason='missing_visible_instances')
    clean = appearance_masks(after_masks)
    candidates = []
    for added in new if addition else [None]:
        novelty = min(_distance(new[added], d) for d in old.values()) if addition else None
        if addition and novelty <= 1:
            continue
        others = [i for i in new if i != added]
        for chosen in combinations(others, len(old)):
            ignored = [i for i in others if i not in chosen]
            current_order = upright_chain(after_masks, exclude=set(new) - set(chosen))
            if not current_order or set(current_order) != set(chosen):
                continue
            pairs = [dict(before=a, after=b, appearanceDistance=_distance(old[a], new[b]))
                     for a, b in zip(order, current_order)]
            if any(p['appearanceDistance'] > 1 for p in pairs):
                continue
            matched_area = sum(new[i]['area'] for i in chosen)
            if sum(new[i]['area'] for i in ignored) > .05 * matched_area:
                continue
            fragments = []
            for i in ignored:
                nearby = []
                for j in chosen:
                    if np.linalg.norm(new[i]['chroma'] - new[j]['chroma']) > 10 or new[i]['area'] > .05 * new[j]['area']:
                        continue
                    distance = cv2.distanceTransform((~clean[j]).astype('uint8'), cv2.DIST_L2, 5)
                    gap = float(distance[clean[i]].min())
                    if gap <= max(2, .015 * np.sqrt(new[j]['area'])):
                        nearby.append(dict(instance=j, gap=gap))
                if len(nearby) != 1:
                    break
                fragments.append(dict(instance=i, assignedTo=nearby[0]['instance'],
                                      gap=nearby[0]['gap'], area=new[i]['area']))
            if len(fragments) != len(ignored):
                continue
            candidates.append(dict(added=added, novelty=novelty, matches=pairs,
                                   ignoredFragments=fragments,
                                   cost=sum(p['appearanceDistance'] for p in pairs)))
    candidates.sort(key=lambda row: row['cost'])
    if not candidates:
        return dict(valid=False, reason='no_complete_consistent_correspondence')
    if len(candidates) > 1 and candidates[1]['cost'] - candidates[0]['cost'] < 1/3:
        return dict(valid=False, reason='ambiguous_correspondence', candidates=candidates)
    winner = candidates[0]
    return dict(valid=True, instance=winner['added'], **{k: v for k, v in winner.items() if k != 'added'},
                alternativeMargin=(candidates[1]['cost'] - winner['cost']) if len(candidates) > 1 else None,
                candidateCount=len(candidates), method='chroma_order_partial_bijection',
                metric='Minimum of Lab ab distance / 18 and hue-angle / 12 degrees; hue only when both saturations >= 100',
                assumption='One-column upright visible parts; one distinct-chroma addition when requested; '
                           'at most 5% nearby same-chroma fragment area; not physical attachment proof.')


def identify_addition(before_image, before_masks, after_image, after_masks, mode='auto'):
    if mode == 'appearance':
        return added_instance(before_image, before_masks, after_image, after_masks)
    result = correspond(before_image, before_masks, after_image, after_masks, addition=True)
    # Preserve the existing non-column path, but never bypass an in-scope failed
    # correspondence (missing parts, changed identity, or ambiguous assignments).
    if mode == 'auto' and result.get('reason') == 'unsupported_before_layout':
        legacy = added_instance(before_image, before_masks, after_image, after_masks)
        return dict(**legacy, correspondenceAttempt=result, routing='legacy_noncolumn_layout')
    return result


def match_corresponding_receivers(before_image, before_masks, current_image, current_masks,
                                 reference_correspondence, receiver_ids):
    current = correspond(before_image, before_masks, current_image, current_masks, addition=False)
    if not current['valid']:
        return dict(valid=False, reason=current['reason'], currentCorrespondence=current)
    goal_to_before = {m['after']: m['before'] for m in reference_correspondence['matches']}
    before_to_current = {m['before']: m['after'] for m in current['matches']}
    if any(i not in goal_to_before for i in receiver_ids):
        return dict(valid=False, reason='receiver_not_matched_to_previous_state')
    return dict(valid=True, method='cross_state_instance_correspondence',
                currentCorrespondence=current,
                matches=[dict(reference=i, before=goal_to_before[i],
                              current=before_to_current[goal_to_before[i]]) for i in receiver_ids])
