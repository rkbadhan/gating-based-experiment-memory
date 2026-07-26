# Generated data

Run `scripts/generate_data.py` to create deterministic JSONL splits.
Run `scripts/generate_adaptive_data.py` for the harder latent-demand splits.

Each JSONL line is one complete persona episode with:

- `events`: controller-visible text and semantic metadata plus hidden truth
- `queries`: delayed questions with exact required source-memory identifiers

The on-disk schema contains both visible and hidden data for reproducibility.
The runtime policy layer receives only the documented visible subset.

No LLM is used to create the sample data.

The adaptive data adds a hidden, per-persona topic-demand profile and one
profile shift. Query history is controller-visible only after each query has
occurred. Balanced fact refreshes present every durable relation at sessions 4
and 9, so re-entry is possible without leaking which relations will matter.
