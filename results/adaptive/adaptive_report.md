# Adaptive-utility gated memory results

- Capacity: **5**
- Warm-up sessions: **3**
- Train episodes: **240**
- Base rollout rows: **110,000**
- DAgger rollout rows: **90,000**
- Final training rows: **150,000**
- Test generation seeds: **47, 53, 59**
- LSTM validation cross-entropy: **2.278**

## Combined policy comparison

| policy | source_survival_accuracy | bootstrap_ci_low | bootstrap_ci_high | oracle_lru_gap_closed | oracle_heuristic_gap_closed |
| --- | --- | --- | --- | --- | --- |
| oracle | 0.875 | 0.869 | 0.881 |  |  |
| adaptive_history | 0.591 | 0.580 | 0.602 | 0.481 | 0.194 |
| adaptive_lstm | 0.580 | 0.569 | 0.591 | 0.461 | 0.162 |
| adaptive_static | 0.527 | 0.515 | 0.538 | 0.365 | 0.012 |
| heuristic | 0.523 | 0.511 | 0.535 |  |  |
| random | 0.329 | 0.319 | 0.337 |  |  |
| lru | 0.328 | 0.319 | 0.337 |  |  |

## Paired policy differences

| first policy | second policy | mean difference | 95% CI low | 95% CI high |
| --- | --- | ---: | ---: | ---: |
| adaptive_history | heuristic | 0.068 | 0.054 | 0.082 |
| adaptive_lstm | heuristic | 0.057 | 0.042 | 0.072 |
| adaptive_history | adaptive_lstm | 0.011 | 0.001 | 0.021 |
| adaptive_history | adaptive_static | 0.064 | 0.052 | 0.077 |

## Current-fact slices

| Slice | Static | History | History + LSTM | Heuristic | LRU | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All current-user queries | 0.593 | 0.666 | 0.654 | 0.588 | 0.334 | 0.910 |
| Long delay (11+ steps) | 0.540 | 0.580 | 0.559 | 0.305 | 0.097 | 0.833 |
| Before profile shift | 0.694 | 0.748 | 0.749 | 0.684 | 0.523 | 0.955 |
| After profile shift | 0.510 | 0.600 | 0.576 | 0.510 | 0.180 | 0.874 |

## Delay-stratified results

| policy | delay_bin | source_survival_accuracy | queries |
| --- | --- | --- | --- |
| adaptive_history | 0-2 | 0.710 | 1167 |
| adaptive_history | 3-5 | 0.711 | 1365 |
| adaptive_history | 6-10 | 0.681 | 2721 |
| adaptive_history | 11+ | 0.466 | 4385 |
| adaptive_lstm | 0-2 | 0.705 | 1167 |
| adaptive_lstm | 3-5 | 0.696 | 1365 |
| adaptive_lstm | 6-10 | 0.678 | 2721 |
| adaptive_lstm | 11+ | 0.449 | 4385 |
| adaptive_static | 0-2 | 0.574 | 1167 |
| adaptive_static | 3-5 | 0.596 | 1365 |
| adaptive_static | 6-10 | 0.621 | 2721 |
| adaptive_static | 11+ | 0.435 | 4385 |
| heuristic | 0-2 | 0.887 | 1167 |
| heuristic | 3-5 | 0.897 | 1365 |
| heuristic | 6-10 | 0.617 | 2721 |
| heuristic | 11+ | 0.251 | 4385 |
| lru | 0-2 | 1.000 | 1167 |
| lru | 3-5 | 0.739 | 1365 |
| lru | 6-10 | 0.220 | 2721 |
| lru | 11+ | 0.088 | 4385 |
| oracle | 0-2 | 0.997 | 1167 |
| oracle | 3-5 | 0.983 | 1365 |
| oracle | 6-10 | 0.946 | 2721 |
| oracle | 11+ | 0.764 | 4385 |
| random | 0-2 | 0.781 | 1167 |
| random | 3-5 | 0.543 | 1365 |
| random | 6-10 | 0.350 | 2721 |
| random | 11+ | 0.128 | 4385 |

The history-aware gate is the best learned controller in this experiment. The
LSTM demand predictor is better than a uniform predictor on validation
(cross-entropy 2.278 versus 2.303), but its extra recurrent signal does not
improve retention over explicit history features.

This experiment measures required-source survival, not final LLM answer
accuracy.
