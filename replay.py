"""Run the retrieval archiving workflow over saved worker receipts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from archive import archive
from intake import read_frames, select_frames
from merge import merge
from scoring import Work, score_shard


def replay(document, capacity):
    if type(capacity) is not int or capacity < 1:
        raise ValueError('batch capacity must be a positive integer')
    query, threshold, plan, frames = read_frames(document)
    returned = select_frames(plan, frames)
    work = Work()
    previews = (score_shard(query, frame, capacity, work) for frame in returned)
    preview = merge(row for row in previews if row is not None)
    return {**archive(preview, threshold), **asdict(work)}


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
