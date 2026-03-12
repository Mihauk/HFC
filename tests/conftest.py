"""Shared pytest fixtures for HFC tests."""

from pathlib import Path

import pytest

from hfc.lattice_gen import load_fahimniya_lattice
from hfc.types import LatticeData

# Path to the cloned Fahimniya data repository
DATA_DIR = Path(__file__).parent.parent / "data" / "fahimniya"


def _data_available() -> bool:
    """Check if the Fahimniya data repository is cloned."""
    return (DATA_DIR / "Lattices" / "Octagonal" / "distance-maximizing" / "H16").exists()


requires_data = pytest.mark.skipif(
    not _data_available(),
    reason="Fahimniya data not available (clone into data/fahimniya/)",
)


@pytest.fixture
def h16() -> LatticeData:
    """Load the H16 (Bolza surface) lattice."""
    return load_fahimniya_lattice("H16", DATA_DIR)


@pytest.fixture
def h64() -> LatticeData:
    """Load the H64 lattice."""
    return load_fahimniya_lattice("H64", DATA_DIR)
