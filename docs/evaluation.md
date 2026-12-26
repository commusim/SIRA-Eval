# Evaluation

## Stages

```bash
sira evaluate --config configs/evaluate_api.yaml --stage plan
sira evaluate --config configs/evaluate_api.yaml --stage generate
sira evaluate --config configs/evaluate_api.yaml --stage judge
sira evaluate --config configs/evaluate_api.yaml --stage grade
sira evaluate --config configs/evaluate_api.yaml --stage report
```

Existing run directories can be re-graded and re-reported offline:

```bash
sira grade  --run-dir results/SIRA-Bench-v1.0
sira report --run-dir results/SIRA-Bench-v1.0
```

## Outputs

- `plan.json`: expanded jobs, task/condition counts, dataset path;
- `answers.jsonl`: append-only generation log (plain or `.gz`);
- `judge.jsonl`: judge records with signatures (plain or `.gz`);
- `checkpoints/<model>/<task>___<condition>.json`: resumable per-item checkpoints;
- `results.jsonl`: answers joined with grades and parse audits;
- `run_meta.json`, `report.md`, `report.json`, `report_stats.csv`: aggregate report.

## Payload

The payload contains only what the task needs:

- recognition and reasoning: `question` and `accompanying_text`;
- verification: `original_question`, `items` and `accompanying_text`.

`protocol.include_output_schema` defaults to `false`; enabling it reproduces runs recorded
before the field was dropped.

## Grading

- answers are parsed with an audited JSON recovery that never completes a truncated object;
- verification is scored label by label against typed references, and only scorable
  reference labels enter the denominator; samples with an unscorable reference are reported
  as `invalid_reference` and excluded;
- multiple choice requires an unambiguous option letter whose option text matches;
- numeric reasoning requires the structured `numeric_answer` field, a canonical unit, and
  agreement with the `answer` text;
- recognition and short-answer reasoning are scored by the fixed-original-gold judge, which
  always sees the original image, the original text and the original gold answer.

## Failure handling

- network failures are marked `error` and are retryable up to `evaluation.max_attempts`;
- empty answers, truncation, and JSON/schema failures are marked separately;
- judge failures never count as model errors; a judge record is reused only when its
  signature matches the answer on disk;
- resume reuses a checkpoint only when its signature and status are valid.

## Reproducibility

`json-repair` is pinned to `>=0.48,<0.57`. Recovery of malformed answer JSON changed in
0.58+, which alters a few dozen format-failure and judge-eligibility counts.
