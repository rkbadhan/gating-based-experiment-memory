# Adaptive-utility results

With five active slots on 300 untouched test personas:

| Policy | Source survival | 95% bootstrap CI |
| --- | ---: | ---: |
| Oracle | 0.875 | 0.869–0.881 |
| History-aware learned gate | 0.591 | 0.580–0.602 |
| History + LSTM demand | 0.580 | 0.569–0.591 |
| Static learned gate | 0.527 | 0.515–0.538 |
| Hand-written heuristic | 0.523 | 0.511–0.535 |
| Random | 0.329 | 0.319–0.337 |
| LRU | 0.328 | 0.319–0.337 |

The history gate beats the heuristic by 0.068 (paired-bootstrap 95% CI
0.054–0.082) and the static gate by 0.064 (0.052–0.077). It closes 48.1% of
the Oracle–LRU gap and 19.4% of the Oracle–heuristic gap.

The LSTM-assisted gate also beats the heuristic, but it trails the simpler
history gate by 0.011 (0.001–0.021). The retention-gate intuition is supported;
this benchmark does not show that recurrent architecture is necessary.

The separation is largest for current facts delayed by at least 11 event steps:
history 0.580, LSTM 0.559, static 0.540, heuristic 0.305, and LRU 0.097.

See `adaptive_report.md` for tables and `adaptive_run_manifest.json` for exact
run settings.
