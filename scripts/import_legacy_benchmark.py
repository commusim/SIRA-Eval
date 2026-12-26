"""Convert an existing legacy benchmark directory into the SIRA-Bench layout."""
from __future__ import annotations

import argparse
import json

from sira.data.normalize import normalize_legacy_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", required=True)
    parser.add_argument("--output", default="data/SIRA-Bench")
    args = parser.parse_args()
    print(json.dumps(normalize_legacy_benchmark(args.legacy, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
