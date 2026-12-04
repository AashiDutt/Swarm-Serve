from pathlib import Path

import pytest

from tabby import read_csv

DATA = Path(__file__).parent / "data"


@pytest.fixture()
def scores():
    return read_csv(DATA / "scores.csv")
