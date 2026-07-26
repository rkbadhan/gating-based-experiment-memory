# Gated Personal Memory POC

This project tests one narrow question:

> Under a fixed memory budget, can a small learned retention gate preserve
> future-useful personal information better than LRU, fixed decay, or simple
> hand-written rules?

Both experiments deliberately isolate retention. Every conversation event
becomes a candidate memory, the active store has a fixed capacity, and policies
compete only on which records survive. The answering metric is deterministic:
a question is answerable when its required source memory is still active.

## The LSTM connection

Memories remain explicit, inspectable text records rather than being stored in
an LSTM hidden state. A small controller assigns a keep score to every record,
and the lowest-scoring record is archived when capacity is exceeded.

V1 tests the general gate idea with static metadata. V2 makes future utility
latent and changing, then compares:

- a static learned gate;
- a gate with visible query-history statistics; and
- the same history gate plus a small NumPy LSTM demand predictor.

This separates the useful LSTM intuition—learn what to retain from experience—
from the stronger claim that an LSTM architecture is necessary.

## What is included

- Deterministic multi-session persona generator
- Hidden world truth separated from controller-visible fields
- Stable facts, updates, temporary facts, hypotheticals, third-party facts,
  retractions, and filler
- Delayed deterministic questions with exact source-memory labels
- Random, FIFO, LRU, fixed-decay, heuristic, oracle, and learned policies
- A structured MLP retention gate
- A text-plus-metadata linear gate
- Latent per-persona interests that change during an episode
- Rollout/DAgger-style training states from bounded memory
- A small LSTM trained with backpropagation through time
- Static-versus-history-versus-LSTM ablations
- Three independent held-out test seeds and bootstrap intervals
- Oracle-gap, critical-memory survival, stale-memory, and false-archive metrics
- Generated train, validation, and test data
- Reproducible experiment report

## Quick start

From this directory:

```bash
python scripts/generate_data.py \
  --output data/sample \
  --train 300 \
  --validation 60 \
  --test 100 \
  --seed 17

python scripts/run_experiments.py \
  --data data/sample \
  --output results/sample \
  --capacity 10 \
  --seed 17

python scripts/run_capacity_sweep.py \
  --data data/sample \
  --models results/sample \
  --output results/sample \
  --capacities 5 10 20 \
  --seed 17
```

Run the harder adaptive-utility experiment:

```bash
python scripts/generate_adaptive_data.py \
  --output data/adaptive \
  --train 240 \
  --validation 60 \
  --test 100 \
  --seed 17 \
  --test-seeds 47 53 59

python scripts/run_adaptive_experiment.py \
  --data data/adaptive \
  --output results/adaptive \
  --capacity 5 \
  --warmup-sessions 3 \
  --lstm-epochs 40 \
  --seed 17
```

The project uses NumPy, pandas, and scikit-learn. No LLM or external API is
needed for either experiment or its verifier.

Run the test suite with Python's built-in `unittest` runner:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Experimental sequence

1. **V1 headroom check:** confirm that Oracle materially beats LRU.
2. **V1 structured gate:** test whether a tiny MLP can learn retention when
   observable semantic tags are available.
3. **V2 adaptive utility:** make utility depend on prior query behavior rather
   than only on visible event tags.
4. **V2 rollout training:** collect bounded states under behavior and learned
   policies to remove the unbounded-history train/serve mismatch.
5. **V2 recurrent ablation:** test whether a small LSTM improves on explicit
   query-history features.
6. **Future extensions:** add write, supersession, and read gates one at a time.

Do not move to an LLM-generated dataset until the deterministic experiment
shows a real Oracle–LRU gap and the learned gate closes a meaningful portion of
it. LLM paraphrasing is useful later for linguistic diversity, not for creating
the hidden truth or labels.

## Primary success criterion

The principal normalized measure is:

```text
oracle_gap_closed =
    (learned_accuracy - lru_accuracy)
    / (oracle_accuracy - lru_accuracy)
```

A promising result closes at least half of the Oracle–LRU gap on held-out
personas and held-out language templates without increasing stale-memory errors.

V2 additionally treats the hand-written heuristic as the practical baseline.
See `docs/code_walkthrough.md` for the implementation flow and
`results/adaptive/adaptive_report.md` for the clean held-out result.
