"""Shared fixtures. The tests use a tiny artificial model instead of real weights."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.tiny_model import write_tiny_model


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a folder with models for two categories."""
    root = tmp_path_factory.mktemp("models")
    write_tiny_model(root / "bottle", "bottle")
    write_tiny_model(root / "screw", "screw")
    return root
