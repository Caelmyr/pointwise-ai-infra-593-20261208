"""Load the catalogue plan and pick returned shard frames for a replay."""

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


def select_frames(plan, frames):
    """The preview uses the most recent returned view of each shard."""
    selected = {}
    for frame in frames:
        if frame.shard in plan:
            selected[frame.shard] = frame
    return selected.values()
