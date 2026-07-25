# Synthetic persona-stream data card

## Contents

| Split | Episodes | Events | Questions |
| --- | ---: | ---: | ---: |
| Train | 300 | 10,200 | 4,537 |
| Validation | 60 | 2,040 | 895 |
| Test | 100 | 3,400 | 1,535 |

Generation seed: `17`.

## Event families

- Persistent user facts
- Persistent user-fact updates
- Temporary user facts
- Hypothetical user statements
- Persistent third-party facts
- Non-memory small talk

Questions cover current user state, current third-party state, temporary recall,
and previously mentioned hypothetical possibilities.

## Language split

Train, validation, and test use different statement and question templates.
This prevents exact sentence-template reuse, although vocabulary and relation
names remain shared. A later LLM-paraphrased evaluation set should broaden the
linguistic distribution further.

## Ground truth and leakage

Each event stores hidden temporal truth alongside its observed representation
for reproducible grading. Non-Oracle policies receive only:

- Text
- Event time
- Subject type and identifier in structured mode
- Relation in structured mode
- Modality and temporal scope in structured mode
- Access and recency metadata

They do not receive future queries, future utility, explicit expiry, values, or
supersession identifiers.

## Was an LLM used?

No. Templates render deterministic structured world events. An LLM is not
needed to construct truth or labels and should never be used as the verifier.

