"""Seeding, logging, hashing, timing and version bookkeeping."""

from __future__ import annotations

import hashlib
import importlib
import logging
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Seed python / numpy RNGs. Model-specific seeds are set in models.py."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str = "house_price") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def timer():
    start = time.perf_counter()
    yield lambda: time.perf_counter() - start


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for pkg in [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "xgboost",
        "lightgbm",
        "catboost",
        "shap",
        "joblib",
        "yaml",
        "matplotlib",
    ]:
        try:
            module = importlib.import_module(pkg)
            versions[pkg] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # noqa: BLE001 - optional artefact bookkeeping only
            versions[pkg] = "not installed"
    try:
        versions["PyYAML"] = versions.pop("yaml")
    except KeyError:
        pass
    return versions


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out
