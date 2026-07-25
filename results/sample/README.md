# Preliminary results

With ten active memory slots on 100 held-out personas:

| Policy | Required-memory survival |
| --- | ---: |
| Oracle | 99.9% |
| Structured MLP gate | 94.4% |
| Text-plus-metadata gate | 85.9% |
| Hand-written heuristic | 74.1% |
| LRU | 57.3% |
| Random | 51.2% |
| Shuffled-label gate | 48.4% |

The structured gate closes 87.0% of the Oracle–LRU gap. The text gate closes
67.2%. The shuffled-label control falls below LRU, which is evidence against
the result being caused by a direct target leak through the training pipeline.

## Memory pressure

At five slots the structured gate closes 50.2% of the Oracle–LRU gap. At twenty
slots the task saturates: both learned gates and Oracle reach 100%, so that
budget is not useful for comparing controllers.

## What this establishes

The generated benchmark has meaningful policy headroom, and a small learned
controller can exploit observable patterns to retain future-useful records
better than recency or simple rules.

## What this does not establish

- Generalisation to natural human conversation
- Learned memory extraction
- Correct semantic supersession
- Task-conditioned retrieval
- End-to-end answer quality
- Benefit from an actual LSTM controller

The next decisive robustness test is an LLM-paraphrased, human-reviewed test
split while preserving the same hidden structured truth and exact verifier.

