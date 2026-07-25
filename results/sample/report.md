# Gated Memory POC Results

- Active memory capacity: **10**
- Gate training rows: **91,800**
- Oracle–LRU accuracy gap: **0.427**

## Policy comparison

| policy | source_survival_accuracy | stale_conflict_presence_rate | false_archive_rate | active_useful_precision | oracle_gap_closed |
| --- | --- | --- | --- | --- | --- |
| oracle | 0.999 | 0.106 | 0.000 | 0.565 |  |
| learned_structured | 0.944 | 0.136 | 0.036 | 0.551 | 0.870 |
| learned_text | 0.859 | 0.128 | 0.090 | 0.518 | 0.672 |
| heuristic | 0.741 | 0.184 | 0.166 | 0.513 |  |
| fifo | 0.592 | 0.064 | 0.261 | 0.393 |  |
| fixed_decay | 0.592 | 0.064 | 0.261 | 0.393 |  |
| lru | 0.573 | 0.070 | 0.273 | 0.381 |  |
| random | 0.512 | 0.100 | 0.312 | 0.369 |  |
| learned_shuffled | 0.484 | 0.094 | 0.330 | 0.380 | -0.208 |

## Interpretation

The benchmark has enough Oracle–LRU headroom to test whether a learned retention policy captures useful memory behaviour.

The primary metric is deterministic source-memory survival. No LLM judge is involved.
