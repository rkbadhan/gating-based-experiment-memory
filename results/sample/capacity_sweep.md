# Memory-capacity sweep

| Capacity | Policy | Query accuracy | Oracle gap closed |
| ---: | --- | ---: | ---: |
| 5 | oracle | 0.819 |  |
| 5 | learned_structured | 0.592 | 0.502 |
| 5 | learned_text | 0.533 | 0.372 |
| 5 | heuristic | 0.408 |  |
| 5 | lru | 0.364 |  |
| 5 | random | 0.309 |  |
| 5 | learned_shuffled | 0.293 | -0.155 |
| 10 | oracle | 0.999 |  |
| 10 | learned_structured | 0.944 | 0.870 |
| 10 | learned_text | 0.859 | 0.672 |
| 10 | heuristic | 0.741 |  |
| 10 | lru | 0.573 |  |
| 10 | random | 0.523 |  |
| 10 | learned_shuffled | 0.484 | -0.208 |
| 20 | oracle | 1.000 |  |
| 20 | learned_text | 1.000 | 1.000 |
| 20 | learned_structured | 1.000 | 1.000 |
| 20 | heuristic | 0.984 |  |
| 20 | random | 0.807 |  |
| 20 | lru | 0.806 |  |
| 20 | learned_shuffled | 0.764 | -0.215 |
