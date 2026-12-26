# Data Format

## benchmark.json

`benchmark.json` is a path index. Every path is relative to `data/SIRA-Bench`.
Each sample contains:

```json
{
  "image_id": "...",
  "paper_id": "...",
  "domain": "...",
  "form": "multiple_choice",
  "image": "images/....png",
  "image_sha256": "...",
  "texts": {
    "original": {"path": "texts/original.json", "key": "..."},
    "full_mismatch": {"path": "texts/full_mismatch.json", "key": "..."},
    "local_conflict": {"path": "texts/local_conflict.json", "key": "..."},
    "systematic_conflict": {"path": "texts/systematic_conflict.json", "key": "..."}
  },
  "qa": {
    "recognition": {"path": "qa/recognition.json", "key": "..."},
    "verification": {"path": "qa/verification.json", "key": "..."},
    "reasoning": {"path": "qa/reasoning.json", "key": "..."}
  },
  "image_variant": null
}
```

For samples with an image variant, `image_variant` is an object containing `name`, `path`,
`image_sha256`, `review_status`, and a reference to `qa/reasoning_image_variant.json`.

## source.jsonl

One JSON object per selected image-text pair. It contains `image_id`, `paper_id`, `domain`,
`form`, image path and hash, and the original `caption`/`reference`.

## Verification format

The released benchmark stores:

```json
{
  "Q": {"q1": "...", "q2": "..."},
  "A": {
    "original": {"q1": "符合支持，...", "q2": "证据不足，..."},
    "full_mismatch": {"q1": "冲突矛盾，..."}
  }
}
```

The released evaluation protocol requires this `Q` / `A` mapping form: one reference string
per item id and condition, with the relation label before the first comma. Reference labels
that are not recognisable are reported as `invalid_reference` and excluded from the
verification denominator.
