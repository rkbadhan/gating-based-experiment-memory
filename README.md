# Gated Personal Memory POC

This project tests one narrow question:

> Under a fixed memory budget, can a small learned retention gate preserve
> future-useful personal information better than LRU, fixed decay, or simple
> hand-written rules?

The first experiment deliberately isolates retention. Every conversation event
becomes a candidate memory, the active store has a fixed capacity, and policies
compete only on which records survive. The answering metric is deterministic:
a question is answerable when its required source memory is still active.

## Why this is not an LSTM

The experiment borrows the *gate* concept from an LSTM without using an LSTM as
the memory store. Memories remain explicit, inspectable text records. A small
controller assigns a keep score to every record, and the lowest-scoring record
is archived when capacity is exceeded.

## What is included

- Deterministic multi-session persona generator
- Hidden world truth separated from controller-visible fields
- Stable facts, updates, temporary facts, hypotheticals, third-party facts,
  retractions, and filler
- Delayed deterministic questions with exact source-memory labels
- Random, FIFO, LRU, fixed-decay, heuristic, oracle, and learned policies
- A structured MLP retention gate
- A text-plus-metadata linear gate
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

The project uses NumPy, pandas, and scikit-learn. No LLM or external API is
needed for the initial experiment.

Run the dependency-free test suite with:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Experimental sequence

1. **Headroom check:** confirm that Oracle materially beats LRU.
2. **Structured gate:** test whether a tiny MLP can learn retention when
   observable semantic tags are available.
3. **Text gate:** test whether wording plus operational metadata is sufficient.
4. **Future extensions:** add write, supersession, and read gates one at a time.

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
