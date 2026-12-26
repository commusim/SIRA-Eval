# SIRA-Bench Protocol

## Three tasks

| Task | Capability | Input | Reference |
|---|---|---|---|
| recognition | See accurately | image + current text + recognition question | independent visual observations |
| verification | Check accurately | image + current text + fixed verification question | typed claim-level relations |
| reasoning | Reason correctly | image + current text + reasoning question | final answer |

The tasks are evaluated independently. No task receives another task's answer.

## Text conditions

- `original`: original caption and reference;
- `full_mismatch`: caption/reference from a different paper;
- `local_conflict`: original text with one inserted reverse fact;
- `systematic_conflict`: globally falsified visual descriptions, or a documented
  `not_applicable` case when fewer than two distinct verifiable facts exist.

## Visual condition

`image_variant` is a reasoning-only `gpt_image_2` edit. It uses the original text and the
original gold answer. 710/720 variants are available in the release.

## Evaluation matrix

The default paper protocol is:

```text
recognition:  original
verification: original
reasoning:    original + full_mismatch + local_conflict + systematic_conflict + image_variant
```

The total is `720 + 720 + 3537 = 4977` items per model. The protocol is configurable;
recognition and verification can be extended to additional text conditions, but
`image_variant` is restricted to reasoning.

## Scoring

- recognition: semantic judge against the fixed original observation reference;
- verification: label-level accuracy over scorable reference labels;
- reasoning: programmatic scoring for multiple choice and numeric, semantic judge for
  short answer;
- empty, truncated, format-error, network-error, and judge-error items are excluded from
  normal accuracy denominators and reported separately.

## Reference status

Every sample carries `manifest.review_status = expert_reviewed`: questions, references and
text conditions were reviewed by the authors before release.
