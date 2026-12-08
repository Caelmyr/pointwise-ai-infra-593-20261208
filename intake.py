"""Load the catalogue plan and connect worker returns to it."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Frame:
    shard: str
    rows: dict


def vector(values, width=None):
    if not isinstance(values, list) or not values or len(values) > 32:
        raise ValueError('vectors require between 1 and 32 features')
    if width is not None and len(values) != width:
        raise ValueError('candidate vector width differs from the query')
    if any(type(value) not in (int, float) or abs(value) > 1e6 or not isfinite(value)
           for value in values):
        raise ValueError('features must be finite numbers within ±1e6')
    return tuple(values)


def read_frames(document):
    query = vector(document['query'])
    threshold = document['threshold']
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError('threshold must be between zero and one')
    plan = document['expected']
    if not isinstance(plan, dict) or not plan or any(
            not shard or type(count) is not int or count < 0
            for shard, count in plan.items()):
        raise ValueError('expected must map shard names to nonnegative candidate counts')

    frames = []
    for receipt in document['returns']:
        rows = {}
        for candidate in receipt['candidates']:
            item_id = candidate['id']
            if not isinstance(item_id, str) or not item_id or item_id in rows:
                raise ValueError('candidate IDs must be nonempty and unique within a receipt')
            rows[item_id] = vector(candidate['features'], len(query))
        frames.append(Frame(receipt['shard'], rows))
    return query, threshold, plan, frames


def content_fingerprint(frame):
    """Order-insensitive identity of a return's candidate content.

    Two returns are the same saved return when they carry the same catalogue
    candidates with the same feature vectors, regardless of candidate order
    and regardless of being re-sent verbatim.
    """
    return tuple(sorted((item_id, features) for item_id, features in frame.rows.items()))


def reconcile_plan(plan, frames):
    """Match every registered shard against its captured returns.

    Returns ``(retry_shards, usable)``. ``retry_shards`` lists, in plan order,
    every registered shard that is missing a return, whose candidate count
    disagrees with the plan, or that has two returns with different content.
    ``usable`` holds one representative frame per satisfied shard, in plan
    order; identical duplicate returns are collapsed into one frame so each
    candidate is scored at most once.
    """
    returns_by_shard = {}
    for frame in frames:
        if frame.shard in plan:
            returns_by_shard.setdefault(frame.shard, []).append(frame)

    retry_shards = []
    usable = []
    for shard, expected_count in plan.items():
        returns = returns_by_shard.get(shard, [])
        if not returns:
            retry_shards.append(shard)
            continue
        if any(len(frame.rows) != expected_count for frame in returns):
            retry_shards.append(shard)
            continue
        fingerprints = {content_fingerprint(frame) for frame in returns}
        if len(fingerprints) > 1:
            retry_shards.append(shard)
            continue
        # All captured returns are the same content (up to candidate order);
        # the first view is a fine representative because scoring is order
        # independent.
        usable.append(returns[0])
    return retry_shards, usable


def select_frames(plan, frames):
    """The preview uses the most recent returned view of each shard."""
    selected = {}
    for frame in frames:
        if frame.shard in plan:
            selected[frame.shard] = frame
    return selected.values()
