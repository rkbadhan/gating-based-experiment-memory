# Generated data

Run `scripts/generate_data.py` to create deterministic JSONL splits.

Each JSONL line is one complete persona episode with:

- `events`: controller-visible text and semantic metadata plus hidden truth
- `queries`: delayed questions with exact required source-memory identifiers

The on-disk schema contains both visible and hidden data for reproducibility.
The runtime policy layer receives only the documented visible subset.

No LLM is used to create the sample data.

