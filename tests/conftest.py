"""Pytest configuration for MiCoTile tests."""

import sys
from pathlib import Path

import pytest

_MICOTILE_PARENT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _MICOTILE_PARENT.parent if _MICOTILE_PARENT.name == "ext" else _MICOTILE_PARENT
for _p in (str(_REPO_ROOT), str(_MICOTILE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def pytest_addoption(parser):
    parser.addoption(
        "--run-micotile-benchmarks",
        action="store_true",
        default=False,
        help="run optional MiCoTile benchmark tests",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "benchmark: optional performance tests excluded from correctness runs",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-micotile-benchmarks"):
        return
    skip_benchmark = pytest.mark.skip(
        reason="need --run-micotile-benchmarks option to run",
    )
    for item in items:
        if "benchmark" in item.keywords:
            item.add_marker(skip_benchmark)
