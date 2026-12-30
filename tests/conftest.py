"""Shared pores for the tests: dimensions of the order of real MD systems."""

import pytest

from panda_md import SlitPore


@pytest.fixture
def slit_pore() -> SlitPore:
    return SlitPore(width_nm=8.0, length_nm=16.0)
