# Catalogue Replay

Catalogue Replay checks a proposed collection record link using a saved retrieval query and local shard returns. It runs with Python 3.11 or newer and the standard library. There is no build or environment setup.

```sh
python3 replay.py fixtures/ordinary.json --batch 2
python3 replay.py fixtures/reconcile.json --batch 2
python3 -m unittest -v
```

Pass one or more input files. The command writes one JSON receipt per file in the order supplied. The `replay.replay(document, capacity)` API accepts the decoded document and returns the same receipt.

Each input holds a `query` feature vector, a `threshold` from zero to one, an `expected` map of shard names to candidate counts, and the captured `returns`. Each receipt names its `shard` and carries `candidates` as IDs with feature vectors. Candidate IDs are unique within a returned shard. The catalogue identifies a candidate by its shard and ID. Query and candidate vectors share a width of one to 32, with finite features from −1,000,000 to 1,000,000. Candidate scores are dot products computed on the CPU. Within a single shard the winning candidate's confidence is its softmax probability over the candidate scores.

An archive receipt identifies an eligible catalogue link. A review receipt leaves the link for manual handling. Receipts also record actual candidates evaluated and the largest block of candidate scores held during scoring. `--batch` sets the maximum number of candidates evaluated together. It applies to scoring scratch space. The input document itself is loaded by the CLI before scoring.
