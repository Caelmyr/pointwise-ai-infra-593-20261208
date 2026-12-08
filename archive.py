"""Convert a scored result into the operator's archiving receipt."""


def archive(preview, threshold):
    """Receipt for a single-shard :class:`~scoring.Preview` (legacy path)."""
    if preview is None:
        return {'decision': 'review', 'winner': None, 'confidence': None, 'retry_shards': []}
    return {
        'decision': 'archive' if preview.confidence >= threshold else 'review',
        'winner': {'shard': preview.shard, 'id': preview.item_id},
        'confidence': preview.confidence,
        'retry_shards': [],
    }


def receipt_for(outcome, threshold, retry_shards=()):
    """Build the receipt body from a whole-library merge outcome.

    Auto-archive requires a unique global top candidate *and* a confidence
    at or above the threshold.  A unique but low-confidence winner is still
    named for the human handler.  A tied top reports the (shared) top
    candidate confidence but leaves the link empty.  With no candidates
    both link and confidence are empty.  Reconciliation failures list every
    registered shard that must be re-fetched and leave link/confidence empty.
    """
    if retry_shards:
        return {
            'decision': 'review',
            'winner': None,
            'confidence': None,
            'retry_shards': list(retry_shards),
        }
    if outcome is None or not outcome.leaders:
        return {
            'decision': 'review',
            'winner': None,
            'confidence': None,
            'retry_shards': [],
        }
    if outcome.unique and outcome.confidence >= threshold:
        shard, item_id = outcome.winner
        return {
            'decision': 'archive',
            'winner': {'shard': shard, 'id': item_id},
            'confidence': outcome.confidence,
            'retry_shards': [],
        }
    if outcome.unique:
        # Complete data, but the unique candidate did not reach threshold:
        # hand it to a human with the candidate identity still visible.
        shard, item_id = outcome.winner
        return {
            'decision': 'review',
            'winner': {'shard': shard, 'id': item_id},
            'confidence': outcome.confidence,
            'retry_shards': [],
        }
    # Tied global top: no single link can be proposed; the reported
    # confidence is the softmax probability of each top-scoring candidate.
    return {
        'decision': 'review',
        'winner': None,
        'confidence': outcome.confidence,
        'retry_shards': [],
    }
