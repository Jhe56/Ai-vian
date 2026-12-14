"""Central configuration for the Ai-vian project.

Keeping the dataset reference here, as well as defining default dataset and csv names
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Dataset reference -----------------------------------------------------
# Kaggle dataset slug in "<owner>/<dataset>" form. This is the single source
# of truth for which dataset the project uses.
DATASETS = {
    "A-M" : "rohanrao/xeno-canto-bird-recordings-extended-a-m",
    "N-Z" : "rohanrao/xeno-canto-bird-recordings-extended-n-z",
} 

DEFAULT_DATASET = "A-M"

CSV_NAMES = {
    "A-M" : "train_extended.csv",
    "N-Z" : "train_extended.csv",
}

CACHE_DIR_ENV_VAR = "KAGGLEHUB_CACHE"

def resolve_cache_dir() -> Path | None:
    """Return the configured cache directory, or None to use kagglehub's default."""
    value = os.environ.get(CACHE_DIR_ENV_VAR)
    return Path(value).expanduser() if value else None