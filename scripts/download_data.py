#!/usr/bin/env python3
"""Download the official Kaggle Ames Housing train/test CSVs into data/.

Primary source: Kaggle (requires a free Kaggle account + API token, via
kagglehub if installed). Fallback: a public GitHub mirror of the same two
files. Both paths are verified against the pinned SHA-256 hashes in
``house_price.constants`` before use; a mismatch aborts loudly.

Usage:
    python scripts/download_data.py            # into data/
    python scripts/download_data.py --dest data/raw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from house_price.data import download_data  # noqa: E402
from house_price.utils import get_logger

log = get_logger("download_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data")
    args = parser.parse_args()
    info = download_data(args.dest)
    for name, meta in info.items():
        log.info(
            "%s: %sx? sha256=%s matches_official=%s",
            name,
            meta["rows"],
            meta["sha256"][:16],
            meta["hash_matches_official"],
        )
    log.info("Done. Files are git-ignored (Kaggle licence) - see data/README.md")


if __name__ == "__main__":
    main()
