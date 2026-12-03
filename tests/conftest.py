from datetime import date

import pytest

from tests.fakes import HashEmbedding
from workstation.config import Settings
from workstation.rag import KnowledgeBase
from workstation.workspace import seed_workspace

TODAY = date(2026, 12, 7)  # a Monday, so the sample calendar is deterministic


@pytest.fixture
def workspace(tmp_path):
    return seed_workspace(tmp_path / "ws", today=TODAY)


@pytest.fixture
def kb(workspace, tmp_path):
    kb = KnowledgeBase(tmp_path / "chroma", embedding_function=HashEmbedding())
    kb.ingest_directory(workspace)
    return kb


@pytest.fixture
def settings(workspace, tmp_path):
    return Settings(
        workspace_dir=workspace, chroma_dir=tmp_path / "chroma", demo_mode=True, web_mode="fixture", _env_file=None
    )
