"""Packaging metadata stays consistent."""

import re
from pathlib import Path

import backtester_mcp


def test_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    m = re.search(r'^version = "([^"]+)"', pyproject.read_text(), re.M)
    assert m and m.group(1) == backtester_mcp.__version__
