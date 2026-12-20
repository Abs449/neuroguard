from pathlib import Path

import pytest

from neuroguard.config import load_config
from neuroguard.data.synthetic import make_dataset


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    make_dataset(out, n_patients=3, n_recordings=1, minutes=6, seed=3)
    return out
