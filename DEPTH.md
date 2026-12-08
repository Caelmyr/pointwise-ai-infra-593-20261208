# Replay design

| Module | Responsibility |
| --- | --- |
| `intake.py` | Read typed feature rows; connect each worker return to the query's catalogue plan; reconcile returns against `expected` (missing shards, count mismatches, conflicting duplicate returns, order-insensitive duplicate collapse). |
| `scoring.py` | Evaluate fixed feature vectors in bounded blocks and summarize each shard's top score with a stable softmax mass and its top candidate IDs. |
| `merge.py` | Reduce the per-shard summaries into one whole-library top score and global softmax confidence, staging at most 8 pending shard results per window and recording the peak. |
| `archive.py` | Produce the operator decision, link and confidence from the global outcome and threshold (unique top + threshold gates archiving; low confidence still names the winner; ties and empty sets leave the link empty). |
| `replay.py` | Wire the same replay API into each input of the CLI and own the per-replay work counters. |

From the fixture file, feature rows and the query go into the scoring loop. Each candidate is scored exactly once in blocks of at most `--batch` rows; the per-shard `ShardResult` carries the shard name, top score, max-shifted softmax mass and the sorted top candidate IDs. The bounded merge folds the shard results into the whole-library outcome, so the reported confidence is the softmax probability of the global first place over every candidate. The archive receipt joins the outcome to the work counters collected during the same replay (`scored_rows`, `peak_score_rows`, `peak_pending_shards`). Reconciliation failures short-circuit to a review receipt listing every registered shard to re-fetch. New input files begin with new replay work counters.
