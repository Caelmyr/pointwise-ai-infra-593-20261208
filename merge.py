"""Select the proposed catalogue link from shard scoring results.

All candidates from all usable shards are reduced together into one
whole-library softmax summary.  Shard results are staged in bounded windows
so the merge never holds more than ``MERGE_STAGE_LIMIT`` pending shard
results at once; the high-water mark is reported on the shared work counter.
"""

from dataclasses import dataclass
from math import exp

MERGE_STAGE_LIMIT = 8


@dataclass(frozen=True)
class GlobalOutcome:
    top_score: float
    confidence: float
    # Sorted ``(shard, candidate_id)`` pairs attaining the global top score.
    leaders: tuple

    @property
    def unique(self):
        return len(self.leaders) == 1

    @property
    def winner(self):
        return self.leaders[0] if self.leaders else None


@dataclass
class _Accumulator:
    peak: float
    mass: float  # sum of exp(score - peak) over every candidate seen
    leaders: tuple


def _merge_one(acc, result):
    result_leaders = tuple((result.shard, item_id) for item_id in result.leader_ids)
    if acc is None:
        return _Accumulator(result.top_score, result.mass, result_leaders)
    if result.top_score > acc.peak:
        # The previous mass was relative to the old peak; rescale it.
        return _Accumulator(
            result.top_score,
            acc.mass * exp(acc.peak - result.top_score) + result.mass,
            result_leaders,
        )
    if result.top_score == acc.peak:
        return _Accumulator(
            acc.peak,
            acc.mass + result.mass,
            tuple(sorted(acc.leaders + result_leaders)),
        )
    # This shard's top is below the global peak: rescale its own mass.
    return _Accumulator(
        acc.peak,
        acc.mass + result.mass * exp(result.top_score - acc.peak),
        acc.leaders,
    )


def _fold_window(acc, window):
    for result in window:
        acc = _merge_one(acc, result)
    return acc


def merge_global(results, work, stage_limit=MERGE_STAGE_LIMIT):
    """Reduce an iterable of :class:`ShardResult` values into a global outcome.

    The staging high-water mark is written to
    ``work.peak_pending_shards``.  Returns ``None`` when no candidate was
    scored.
    """
    acc = None
    staged = []
    for result in results:
        if result is None or result.top_score is None:
            continue
        staged.append(result)
        if len(staged) > work.peak_pending_shards:
            work.peak_pending_shards = len(staged)
        if len(staged) >= stage_limit:
            acc = _fold_window(acc, staged)
            staged.clear()
    if staged:
        acc = _fold_window(acc, staged)
    if acc is None:
        return None
    return GlobalOutcome(
        top_score=acc.peak,
        confidence=1.0 / acc.mass,
        leaders=tuple(sorted(acc.leaders)),
    )


def merge(previews):
    """Select the highest-scoring preview from the returned shards."""
    return max(previews, key=lambda row: row.score, default=None)
