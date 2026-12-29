"""What several tests need."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def word_lists() -> Path:
    """Download the word lists for the search of Mem0, unless they are there already, and return their folder.

    Tests that switch the network off need them before that.
    """
    pytest.importorskip("fastembed")
    from fastembed import SparseTextEmbedding
    from fastembed.common.utils import define_cache_dir

    SparseTextEmbedding("Qdrant/bm25")
    folder: Path = define_cache_dir()
    return folder
