# SIRA: Towards Scientific Image Reliable Reasoning Assessment

Paper: **SIRA: Towards Scientific Image Reliable Reasoning Assessment** — https://arxiv.org/abs/2612.42332

SIRA is the code and data release for the **Scientific Image Reliable Reasoning Assessment**
benchmark. It studies whether multimodal models can (1) recognize visual facts, (2) verify
image-text evidence, and (3) reason correctly when scientific figures are paired with
original, mismatched, locally conflicting, systematically conflicting, or visually edited
inputs.

## Links

| Resource | URL |
|---|---|
| Paper | https://arxiv.org/abs/2612.42332 |
| Project page | https://commusim.github.io/SIRA/ |
| Benchmark dataset | https://huggingface.co/datasets/commusim-hf/SIRA-Bench |
| Evaluation results | https://huggingface.co/datasets/commusim-hf/SIRA-Bench-Results |
| Author homepage | https://commusim.github.io/ |

The repository contains:

- a frozen **720-sample** benchmark (`data/SIRA-Bench`);
- the 720 raw image-text pairs used as construction inputs (`source.jsonl`);
- a reproducible construction pipeline from raw pairs to questions, text conditions,
  image variants, and a frozen benchmark;
- a resumable evaluation pipeline for API models and local Hugging Face models;
- audited JSON parsing, schema validation, hashing, checkpointing, label-level verification
  scoring, a fixed-original-gold judge, and Markdown/JSON reports;
- the released evaluation results (`results/SIRA-Bench-v1.0`) and review material (`audit/`).

## Benchmark at a glance

| Item | Value |
|---|---:|
| Samples | 720 |
| Subject groups | 8 |
| Question forms | multiple choice / short answer / numeric, 240 each |
| Text conditions | original / full_mismatch / local_conflict / systematic_conflict |
| Visual condition | gpt_image_2, reasoning only, 710/720 available |
| Tasks | recognition / verification / reasoning |
| Default evaluation items per model | 4,977 |

`systematic_conflict` has 53 legitimate `not_applicable` cases. Missing image variants
(10 samples) and `not_applicable` texts are retained as missing denominators and are
never filled with zero. References were reviewed by the authors
(`manifest.review_status = expert_reviewed`).

## Installation

```bash
git clone https://github.com/commusim/SIRA-Eval.git SIRA
cd SIRA
python -m pip install -e .
# optional local Hugging Face models
python -m pip install -e ".[local]"
```

`json-repair` is pinned to `>=0.48,<0.57`: recovery of malformed answer JSON changed in
0.58+, which shifts a few dozen format-failure and judge-eligibility counts.

The evaluation code requires an OpenAI-compatible endpoint for API models and for the
judge. Set the API key environment variable named in the configuration, for example:

```bash
export OPENAI_API_KEY=...
```

## Get the data

The benchmark and the released results are published as Hugging Face datasets and are not
stored in this repository:

```bash
hf download commusim-hf/SIRA-Bench --repo-type dataset --local-dir data/SIRA-Bench
```

## Validate the released data

```bash
sira validate --data data/SIRA-Bench
python scripts/audit_benchmark.py --data data/SIRA-Bench --output audit
```

Validation checks sample counts, quotas, image hashes, text/QA coverage and `source.jsonl`
identity without calling any model. The audit script additionally verifies every image and
variant hash, the `MANIFEST.json` checksums, and writes per-sample review material.

## Build from the 720 selected pairs

Construction starts directly from `data/SIRA-Bench/source.jsonl`; it does **not** perform
PDF extraction or stratified selection.

```bash
sira build --config configs/build.yaml            # QA + text variants + image variants + freeze
sira build --config configs/build.yaml --stage qa # or one stage at a time
```

Every stage writes per-sample checkpoints and appends to JSONL logs. Interrupted runs
resume only when the source, prompt, model, and image signatures match.

## Evaluate

```bash
sira evaluate --config configs/evaluate_api.yaml --stage plan
sira evaluate --config configs/evaluate_api.yaml --stage generate
sira evaluate --config configs/evaluate_api.yaml --stage judge
sira evaluate --config configs/evaluate_api.yaml --stage grade
sira evaluate --config configs/evaluate_api.yaml --stage report
sira evaluate --config configs/evaluate_local.yaml   # local Hugging Face model
```

The default protocol is:

```yaml
recognition:  [original]
verification: [original]
reasoning:    [original, full_mismatch, local_conflict, systematic_conflict, image_variant]
```

The payload sent to a model contains only the question (or the grouped verification items)
and the accompanying text. `protocol.include_output_schema` is `false` by default and exists
only to reproduce runs recorded before the field was dropped.

Outputs are written under `runs/eval_*`:

```text
runs/eval_api/
├── plan.json
├── answers.jsonl
├── judge.jsonl
├── checkpoints/<model>/<task>___<condition>.json
├── results.jsonl
├── run_meta.json
├── report.md / report.json / report_stats.csv
```

The report contains:

- model scope and data sources;
- request status and judge completion per model;
- three-layer results on `original`;
- five-condition results;
- failure structure and limitations.

Verification is reported once, at label level: the denominator is the number of scorable
reference labels. Failed, empty, truncated, format-failed and judge-failed items never
enter accuracy denominators.

## Released results

The released answers, judge records, grades and report for ten API models plus the locally
deployed `Qwen3.5-27B` are published as the Hugging Face dataset
`commusim-hf/SIRA-Bench-Results`:

```bash
hf download commusim-hf/SIRA-Bench-Results --repo-type dataset --local-dir results/SIRA-Bench-v1.0
```

After downloading them, rebuild or re-grade with:

```bash
sira report --run-dir results/SIRA-Bench-v1.0
sira grade  --run-dir results/SIRA-Bench-v1.0
```

`audit/` contains benchmark and item-level review material; see `audit/README.md`.

## Repository layout

```text
SIRA/
├── data/SIRA-Bench/          # frozen benchmark, source.jsonl, dataset card, checksums
├── results/SIRA-Bench-v1.0/  # released answers, judge records, grades and report
├── audit/                    # benchmark and item-level review material
├── schemas/                  # JSON Schemas for data and responses
├── sira/utils/               # paths, hashing, JSON repair, schema, resume
├── sira/data/                # benchmark/source loaders, normalization, validation
├── sira/construction/        # raw pairs -> QA -> variants -> freeze
├── sira/evaluation/          # protocol, models, runner, graders, judge, report, legacy import
├── sira/prompts/             # construction and evaluation prompts
├── sira/cli/                 # `sira` command-line interface
├── configs/                  # build/evaluation configurations
├── scripts/                  # audit and item-table exporters
├── docs/                     # protocol and data-format documentation
└── tests/                    # lightweight offline tests
```

## Notes

- `data/SIRA-Bench/source.jsonl` contains the 720 selected image-text pairs only.
  `full_mismatch` donors are selected from this same pool across different papers.
- The released benchmark is authoritative. Rebuilding with a generative model can produce
  different valid QA/perturbations because model outputs are not bitwise deterministic.
- Source figure copyright remains with the original paper authors. See
  `data/SIRA-Bench/DATASET_CARD.md` and `DATA_LICENSE.md`.