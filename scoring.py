"""CPU scoring and per-shard model summaries."""

from dataclasses import dataclass
from itertools import islice
from math import exp, fsum


@dataclass
class Work:
    scored_rows: int = 0
    peak_score_rows: int = 0


@dataclass(frozen=True)
class Preview:
    shard: str
    item_id: str
    score: float
    confidence: float
    tied: int


def score_block(query, rows):
    return [(item_id, fsum(q * x for q, x in zip(query, features)))
            for item_id, features in rows]


def score_shard(query, frame, capacity, work):
    rows = iter(frame.rows.items())
    peak = None
    mass = 0.0
    tied = 0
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
