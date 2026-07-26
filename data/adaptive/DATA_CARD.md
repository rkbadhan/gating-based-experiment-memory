# Adaptive personal-memory data card

## Purpose

This deterministic synthetic dataset tests whether a bounded memory controller
can infer changing future utility from a user's prior query behavior.

## Contents

- 240 training personas
- 60 validation personas
- Three independent test sets of 100 personas (seeds 47, 53, and 59)
- 12 sessions per persona
- 65 candidate memory events per persona
- Approximately 32 delayed questions per persona

## Hidden process

Each persona begins with three high-demand relations. A second profile, with
one overlapping and two new relations, becomes active between sessions 6 and
8. Most current-fact questions follow the active profile, with exploration and
temporary/hypothetical questions mixed in.

The JSONL files contain hidden profiles and exact source identifiers for
reproducibility. Non-Oracle policy feature builders do not expose them.

## Balanced refresh and warm-up

All ten durable user relations are refreshed in sessions 4 and 9. The refresh
frequency is identical across relations and therefore does not reveal demand.
The experiment observes three sessions before applying its five-slot budget.
These controls let the policy select based on observed demand and recover after
a profile shift.

## Generation and grading

No LLM, external API, or LLM judge is used. Natural-language statements and
questions use split-specific templates. A query succeeds only when its exact
required source record is active.

## Limits

This is synthetic templated conversation, not natural chat. The warm-up and
balanced refresh are experimental controls rather than claims about a
production memory architecture. Source survival is not final answer quality.
