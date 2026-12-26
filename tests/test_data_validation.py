from pathlib import Path

from sira.data.validate import validate_dataset


def test_bundled_benchmark_validates():
    root = Path("data/SIRA-Bench")
    if not (root / "benchmark.json").is_file():
        return
    report = validate_dataset(root)
    assert report.ok, report.errors
    assert report.stats["samples"] == 720
    assert report.stats["image_variants"] == 710
