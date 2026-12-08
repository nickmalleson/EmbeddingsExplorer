"""Where the data folder lives (it differs between machines; it is never in git)."""

import os
import tomllib
from pathlib import Path

# Repository root: src/embedding_explorer/config.py -> parents[2]
REPO_ROOT = Path(__file__).resolve().parents[2]

# Environment variable that overrides the data folder location
DATA_ENV_VAR = "EMBEDDING_EXPLORER_DATA"

# Optional, git-ignored, per-machine settings file, e.g.  data_dir = "/Volumes/External/embeddings"
LOCAL_SETTINGS = REPO_ROOT / "settings.local.toml"


def data_dir() -> Path:
    """Return the data folder, creating it if needed.

    Precedence: the EMBEDDING_EXPLORER_DATA environment variable, then `data_dir` in
    settings.local.toml at the repo root, then `<repo>/data`.
    """
    path = os.environ.get(DATA_ENV_VAR)
    if not path and LOCAL_SETTINGS.exists():
        with open(LOCAL_SETTINGS, "rb") as f:
            path = tomllib.load(f).get("data_dir")
    d = Path(path).expanduser() if path else REPO_ROOT / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d
