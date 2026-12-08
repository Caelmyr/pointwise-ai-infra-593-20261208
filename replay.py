"""Run the retrieval archiving workflow over saved worker receipts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from archive import receipt_for
from intake import read_frames, reconcile_plan
from merge import merge_global
from scoring import Work, score_shard_result


def replay(document, capacity):
    if type(capacity) is not int or capacity < 1:
        raise ValueError('batch capacity must be a positive integer')
    query, threshold, plan, frames = read_frames(document)
    retry_shards, usable = reconcile_plan(plan, frames)

    # Fresh work counters for every replay call (each CLI input gets its own
    # replay, so receipts never share scoring or merge accounting).
    work = Work()

    if retry_shards:
        # Incomplete or conflicting returns: no whole-library score is
        # trusted; list every registered shard that needs another fetch.
        return {
            **receipt_for(None, threshold, retry_shards),
            **asdict(work),
        }

    results = (score_shard_result(query, frame, capacity, work) for frame in usable)
    outcome = merge_global(results, work)
    return {
        **receipt_for(outcome, threshold),
        **asdict(work),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='+', type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    for path in args.input:
        try:
            document = json.loads(path.read_text(encoding='utf-8'))
            receipt = replay(document, args.batch)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f'{path}: {exc}')
        print(json.dumps(receipt, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
