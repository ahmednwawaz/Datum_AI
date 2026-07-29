from __future__ import annotations

import pytest

from datum.cache import CacheLayer
from datum.config import load_settings
from datum.dataset import load_dataset


@pytest.fixture(scope="session")
def settings():
    return load_settings(require_api_key=False)


@pytest.fixture(scope="session")
def profile_cache(settings, tmp_path_factory):
    # A throwaway cache directory keeps tests independent of any cache the
    # developer has already warmed.
    cache = CacheLayer(tmp_path_factory.mktemp("cache"), "profile")
    yield cache
    cache.close()


@pytest.fixture(scope="session")
def titanic(profile_cache):
    dataset = load_dataset("titanic", profile_cache)
    yield dataset
    dataset.close()


@pytest.fixture(scope="session")
def variant(profile_cache):
    dataset = load_dataset("titanic_variant", profile_cache)
    yield dataset
    dataset.close()


@pytest.fixture(scope="session")
def nyc311(profile_cache):
    dataset = load_dataset("nyc311", profile_cache)
    yield dataset
    dataset.close()
