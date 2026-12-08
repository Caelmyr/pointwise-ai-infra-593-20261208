"""CPU scoring and per-shard model summaries."""

from dataclasses import dataclass
from itertools import islice
from math import exp, fsum


@dataclass
class Work:
    scored_rows: int = 0
    peak_score_rows: int = 0
    peak_pending_shards: int = 0


@dataclass(frozen=True)
class Preview:
    shard: str
    item_id: str
    score: float
    confidence: float
    tied: int


@dataclass(frozen=True)
class ShardResult:
    """Everything the global merge needs from one scored shard.

    ``mass`` is the shard's softmax denominator measured against its own top
    score, and ``leader_ids`` are the (sorted) candidate IDs tying at that
    top score.
    """

    shard: str
    top_score: float
    mass: float
    leader_ids: tuple
    candidate_count: int


def score_block(query, rows):
    return [(item_id, fsum(q * x for q, x in zip(query, features)))
            for item_id, features in rows]


def score_shard(query, frame, capacity, work):
    rows = iter(frame.rows.items())
    peak = None
    mass = 0.0
    tied = 0
    item_id = None
    while block := list(islice(rows, capacity)):
        scores = score_block(query, block)
        work.scored_rows += len(scores)
        work.peak_score_rows = max(work.peak_score_rows, len(scores))
        block_peak = max(score for _, score in scores)
        block_tied = sum(score == block_peak for _, score in scores)
        if peak is None or block_peak > peak:
            mass = 0.0 if peak is None else mass * exp(peak - block_peak)
            peak = block_peak
            item_id = min(key for key, score in scores if score == peak)
            tied = block_tied
        elif block_peak == peak:
            item_id = min(item_id, min(key for key, score in scores if score == peak))
            tied += block_tied
        mass += fsum(exp(score - peak) for _, score in scores)
        del scores
    if peak is not None:
        return Preview(frame.shard, item_id, peak, 1.0 / mass, tied)
    return None


def score_shard_result(query, frame, capacity, work):
    """Score every candidate of one shard exactly once in bounded blocks.

    Dot products are evaluated block by block with at most ``capacity`` rows
    in a scoring block; the returned summary is order independent.
    """
    rows = iter(frame.rows.items())
    scored = []
    while block := list(islice(rows, capacity)):
        block_scores = score_block(query, block)
        work.scored_rows += len(block_scores)
        work.peak_score_rows = max(work.peak_score_rows, len(block_scores))
        scored.extend(block_scores)
    if not scored:
        return ShardResult(frame.shard, None, 0.0, (), 0)
    top_score = max(score for _, score in scored)
    mass = fsum(exp(score - top_score) for _, score in scored)
    leader_ids = tuple(sorted(item_id for item_id, score in scored if score == top_score))
    return ShardResult(frame.shard, top_score, mass, leader_ids, len(scored))
