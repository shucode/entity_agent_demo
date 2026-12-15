from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_pack_dir() -> Path:
    return ROOT / "packs" / "_tiny"
