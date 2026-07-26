# Code walkthrough

## Experimental flow

```mermaid
flowchart TD
    A["Generate persona events"] --> B["Generate hidden changing demand"]
    B --> C["Observe prior queries"]
    C --> D["Score active memories"]
    D --> E["Archive lowest score"]
    E --> F["Check exact source survival"]
```

The experiment keeps world truth and grading deterministic. No language model
creates labels or decides whether an answer is correct.

## Main files

| File | Responsibility |
| --- | --- |
| `adaptive_generator.py` | Creates hidden demand profiles, profile shifts, balanced relation refreshes, and delayed questions. |
| `experiment.py` | Implements the bounded active store and source-survival metrics. |
| `adaptive.py` | Builds history features, collects rollout states, trains gates, and evaluates hard slices. |
| `recurrent.py` | Implements a small NumPy LSTM, BPTT, Adam, validation checkpointing, and demand prediction. |
| `policies.py` | Contains random, LRU, heuristic, Oracle, and policy interfaces. |
| `run_adaptive_experiment.py` | Runs the complete train, DAgger-style rollout, evaluation, bootstrap, and reporting pipeline. |

## What the controller sees

For each active memory, the static gate sees age, access state, same-key state,
subject type, relation, modality, and temporal scope.

The history gate additionally sees only prior behavior:

- relation query count and share;
- fast and slow exponential summaries;
- sessions since the relation was queried;
- total prior questions; and
- short-versus-long momentum.

The LSTM consumes one normalized relation-query vector per session. Its forget,
input/write, output, and candidate gates update a hidden demand state. The
retention controller receives only the LSTM's predicted demand probability for
the candidate memory's relation, plus the ordinary history features.

Hidden future questions, profile assignments, values, supersession truth, and
future-utility labels are not feature inputs.

## Rollout training

V1 built training rows from an unbounded event log. V2 instead executes actual
five-slot memories under random, LRU, heuristic, and provisional learned
policies. Every overflow state receives a deterministic future-utility target.
Final gates train on a balanced sample of behavior-policy and learned-policy
states.

This is DAgger-style state collection: the controller learns from states that
its own earlier decisions can create.

## Reading the ablation

- Static versus history asks whether behavior contains useful signal beyond
  visible event tags.
- History versus LSTM asks whether learned recurrence adds value beyond direct
  summaries of the same prior questions.
- Learned gates versus heuristic ask whether training is pragmatically useful.
- Oracle versus LRU establishes available headroom.

The clean result supports behavior-aware learned retention. It does not support
the stronger claim that the LSTM is better than simpler history features.
