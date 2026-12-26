# Construction

Construction starts from the 720 selected image-text pairs in
`data/SIRA-Bench/source.jsonl`. There is no PDF extraction and no stratified selection.

## Order

1. **Reasoning QA**: generate one reasoning question and reference answer from the image,
   caption, and reference.
2. **Recognition QA**: generate independent visual observations needed by the reasoning QA.
3. **Fixed verification question**: generate one neutral question reused across all text
   conditions.
4. **Text conditions**:
   - `original`: copy the source pair;
   - `full_mismatch`: pick a donor from the 720-pair pool, different paper first, same
     domain preferred;
   - `local_conflict`: generate one false claim and insert it at a seeded sentence boundary;
   - `systematic_conflict`: rewrite every eligible verifiable visual fact, or return
     `not_applicable` with a reason.
5. **Verification references**: generate one typed claim-level reference per available
   condition using the fixed question.
6. **Image variant**: plan a question-conditioned edit, screen the instruction, call the
   image editor, and review the original/edited contact sheet.
7. **Freeze**: validate schema, quota, source identity, image hashes, and write
   `benchmark.json`, `source.jsonl`, text/QA tables, images, and `MANIFEST.json`.

## Resume

Each sample is checkpointed under `runs/build/cases/` and `runs/build/variants/`.
The signature covers the source record, image hash, construction configuration, model
identity, and prompt version. Invalid or mismatched checkpoints are not reused.
