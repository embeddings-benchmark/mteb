"""Build local 2M-Belebele reranking data without reading answer audio."""

import argparse
import logging
from pathlib import Path

from mteb.tasks.reranking.multilingual._belebele_audio_data import (
    SOURCE_SIZES,
    cache_root,
    prepare_subset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=cache_root())
    parser.add_argument(
        "--language", choices=SOURCE_SIZES, nargs="+", default=list(SOURCE_SIZES)
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    for subset in args.language:
        print(prepare_subset(args.output_dir, subset))


if __name__ == "__main__":
    main()
