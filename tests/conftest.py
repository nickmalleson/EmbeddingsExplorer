import sys
from pathlib import Path

import pytest

# Let tests `import helpers` (tests/helpers.py) directly
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def tmp_data_dir(monkeypatch, tmp_path):
    """Point the package's data folder at a fresh temporary directory."""
    from embedding_explorer import config

    d = tmp_path / "data"
    monkeypatch.setenv(config.DATA_ENV_VAR, str(d))
    return d
