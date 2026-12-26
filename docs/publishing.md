# Publishing

The release is split: code on GitHub, data and results on Hugging Face.

## Code (GitHub)

```bash
git init
git lfs install
git add .gitignore .gitattributes README.md LICENSE DATA_LICENSE.md CITATION.cff \
  pyproject.toml requirements.txt Makefile configs schemas sira docs scripts tests
git commit -m "Release the SIRA evaluation toolkit"
git remote add origin <repository-url>
git push -u origin main
```

`data/`, `results/` and `audit/` are ignored: they are published as datasets.

Before publishing, replace the placeholder repository URL in `CITATION.cff` and update the
author list. Verify the release with:

```bash
python -m compileall -q sira scripts
python -m pytest -q
```

## Benchmark (Hugging Face)

`data/SIRA-Bench` is uploaded as the dataset repository `commusim-hf/SIRA-Bench`. Its `README.md`
carries the dataset card. Refresh checksums and re-check for endpoints before uploading:

```bash
python scripts/redact_dataset_provenance.py --data data/SIRA-Bench
sira validate --data data/SIRA-Bench
hf upload commusim-hf/SIRA-Bench data/SIRA-Bench . --repo-type dataset
```

## Results (Hugging Face)

`results/SIRA-Bench-v1.0` is uploaded as the dataset repository
`commusim-hf/SIRA-Bench-Results`. Records are plain JSONL without machine paths or endpoints.
