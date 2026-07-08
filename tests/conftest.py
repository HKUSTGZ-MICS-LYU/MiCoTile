"""Pytest configuration for MiCoTile tests."""


import pytest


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
