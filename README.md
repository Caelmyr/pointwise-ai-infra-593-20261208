# Catalogue Replay

Catalogue Replay checks a proposed collection record link using a saved retrieval query and local shard returns. It runs with Python 3.11 or newer and the standard library. There is no build or environment setup.

```sh
python3 replay.py fixtures/ordinary.json --batch 2
python3 replay.py fixtures/reconcile.json --batch 2
python3 -m unittest -v
```

Pass one or more input files. The command writes one JSON receipt per file in the order supplied. The `replay.replay(document, capacity)` API accepts the decoded document and returns the same receipt.

Each input holds a `query` feature vector, a `threshold` from zero to one, an `expected` map of shard names to candidate counts, and the captured `returns`. Each receipt names its `shard` and carries `candidates` as IDs with feature vectors. Candidate IDs are unique within a returned shard. The catalogue identifies a candidate by its shard and ID. Query and candidate vectors share a width of one to 32, with finite features from −1,000,000 to 1,000,000. Candidate scores are dot products computed on the CPU.

When every registered shard has exactly one usable return (re-sent verbatim and equal-content returns that differ only in candidate order are the same return; identical duplicates are collapsed), all candidates from all shards are scored together for the confidence: the winning candidate's confidence is the whole-library softmax probability over every candidate score (stable max-shifted `fsum` reduction, matching a single global pass within 1e-12). The archive decision is `archive` only when the global top score is unique and its confidence reaches the threshold. A unique but low-confidence winner is still named in `winner` for the operator; a tied global top leaves `winner` null but reports the top candidates' shared confidence; with no candidates both `winner` and `confidence` are null.

If a registered shard has no return, a return whose candidate count disagrees with `expected`, or two returns with different content, the receipt is a `review` with `winner` and `confidence` null and `retry_shards` listing every registered shard that must be re-fetched (in plan order).

An archive receipt identifies an eligible catalogue link. A review receipt leaves the link for manual handling. Receipts also record actual candidates evaluated (`scored_rows`), the largest candidate block scored at once (`peak_score_rows`, bounded by `--batch`), and the high-water mark of shard scoring results staged together during the bounded merge (`peak_pending_shards`, at most 8). `--batch` sets the maximum number of candidates evaluated together. It applies to scoring scratch space. The input document itself is loaded by the CLI before scoring. Each `replay` call (and each CLI input file) starts with fresh work counters and only uses that document's returns.
