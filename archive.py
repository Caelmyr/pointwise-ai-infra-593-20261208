"""Convert a scored result into the operator's archiving receipt."""


def archive(preview, threshold):
    if preview is None:
        return {'decision': 'review', 'winner': None, 'confidence': None, 'retry_shards': []}
    return {
        'decision': 'archive' if preview.confidence >= threshold else 'review',
        'winner': {'shard': preview.shard, 'id': preview.item_id},
        'confidence': preview.confidence,
        'retry_shards': [],
    }
