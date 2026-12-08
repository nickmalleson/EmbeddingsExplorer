import numpy as np
import pytest

import helpers  # registers "fake"
from embedding_explorer.sources import available_sources, get_source


def test_registry_returns_cached_instance():
    assert get_source("fake") is get_source("fake")
    assert "fake" in available_sources()


def test_unknown_source():
    with pytest.raises(KeyError, match="fake"):
        get_source("nope")


def test_valid_mask_int_and_nan():
    s = get_source("fake")
    q = np.array([[1, -128], [2, 3]], np.int8)  # bands x pixels
    assert s.valid_mask(q, axis=0).tolist() == [True, False]
    f = np.array([[0.1, np.nan], [0.2, 0.3]], np.float32)
    assert helpers.FloatFake().valid_mask(f, axis=0).tolist() == [True, False]


def test_check_year():
    with pytest.raises(ValueError, match="2025"):
        get_source("fake").check_year(2016)
