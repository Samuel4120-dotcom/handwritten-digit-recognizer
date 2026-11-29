"""Shared pytest fixtures."""

import pytest
from drawing import ONE, SEVEN, draw


@pytest.fixture
def seven():
    return draw(SEVEN)


@pytest.fixture
def one():
    return draw(ONE)
