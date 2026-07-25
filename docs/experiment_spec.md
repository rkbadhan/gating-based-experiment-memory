# Experiment specification

## Research claim

A small learned controller can manage explicit long-term agent memory by
predicting which individual records are likely to have future utility.

This POC tests only retention. It does not yet claim successful write
extraction, semantic merging, contradiction resolution, or learned retrieval.

## Hypotheses

### H0

At equal memory capacity, a learned retention gate does not outperform LRU or a
hand-written policy on delayed memory survival.

### H1

At equal memory capacity, a learned retention gate improves delayed
source-memory survival and closes a meaningful fraction of the Oracle–LRU gap.

## Experimental unit

One episode is a fictional person's multi-session conversation stream.

The generator first creates structured world events and exact temporal truth.
It then renders those events into natural-language statements using
split-specific templates. Future questions refer to exact source events, which
makes verification deterministic.

## Experimental controls

- Same episodes for every policy
- Same memory capacity
- Same candidate memories
- Same deterministic query verifier
- Policies differ only in retention ranking
- Future query schedules and validity fields are hidden from non-Oracle
  policies

## Policies

- Random
- FIFO
- LRU
- Fixed exponential decay
- Observable-feature heuristic
- Shuffled-label learned control
- Structured MLP gate
- Text-plus-operational-metadata linear gate
- Oracle future-utility policy

## Primary metrics

1. Source survival accuracy: required source memory remains active.
2. Oracle gap closed.
3. False archive rate: archived records that are needed later.
4. Active useful precision: fraction of active memory with future utility.
5. Stale-conflict presence rate: outdated conflicting facts remain active at
   query time. This is not yet an answer-error metric.

The shuffled-label controller is a leakage/control check. If it performs like
the correctly trained gate, the pipeline is leaking future information or the
evaluation does not depend on learned targets.

## Stop/go rules

1. If Oracle beats LRU by less than 0.10, increase task difficulty before
   training larger controllers.
2. If the structured gate cannot beat LRU, inspect target construction and
   policy state before adding semantic models.
3. If structured succeeds but text fails, the bottleneck is semantic
   extraction rather than retention control.
4. Add a write gate only after retention shows measurable value.
5. Add an LLM only for broader language variation or end-to-end answering, not
   for hidden-truth generation or grading.

## Leakage protections

Non-Oracle policies must never receive:

- `value`
- `previous_value`
- `supersedes_event_id`
- `valid_until_step`
- future question schedules
- future-utility targets

Structured semantic fields are allowed because this stage intentionally assumes
that a common extractor has already identified subject, relation, modality, and
temporal scope. The later text-only experiment removes those semantic fields.

## Next experiments

1. Write gate: `ADD` versus `IGNORE`.
2. Update gate: `SUPERSEDE`, `RETRACT`, or `COEXIST`.
3. Read gate: task-conditioned memory activation.
4. Joint gate controller.
5. Streaming LoCoMo/LongMemEval adapter.
6. Cross-domain transfer to incident or coding-agent memory.
