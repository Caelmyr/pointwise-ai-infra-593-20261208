"""Select the highest-scoring preview from the returned shards."""


def merge(previews):
    return max(previews, key=lambda row: row.score, default=None)
