# Replay design

| Module | Responsibility |
| --- | --- |
| `intake.py` | Read typed feature rows and connect each worker return to the query's catalogue plan. |
| `scoring.py` | Evaluate fixed feature vectors in bounded blocks and summarize the highest score with its shard-local confidence. |
| `merge.py` | Select the proposed catalogue link from shard previews. |
| `archive.py` | Produce an operator decision from the preview and confidence threshold. |
| `replay.py` | Wire the same replay API into each input of the CLI. |

From the fixture file, feature rows and the query go into the scoring loop. The per-shard summary carries the shard name, candidate ID, top score and confidence. The archive receipt joins the outcome to the work counters collected during the same replay. New input files begin with new replay work counters.
