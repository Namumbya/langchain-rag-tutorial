import pytest
from langchain_core.documents import Document

from rag.ingest import _with_title_header, load_documents, split_documents


def test_load_documents_reads_markdown_and_skips_attribution(tmp_path):
    (tmp_path / "a.md").write_text("# Alpha\n\nContent A", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Beta\n\nContent B", encoding="utf-8")
    (tmp_path / "ATTRIBUTION.md").write_text("should be skipped", encoding="utf-8")
    (tmp_path / "empty.md").write_text("   ", encoding="utf-8")

    documents = load_documents(tmp_path)

    titles = {doc.metadata["title"] for doc in documents}
    assert titles == {"Alpha", "Beta"}
    assert all(doc.metadata["source"] for doc in documents)


def test_load_documents_missing_dir_raises(tmp_path):
    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError, match="No knowledge base"):
        load_documents(missing)


def test_load_documents_empty_dir_raises(tmp_path):
    with pytest.raises(RuntimeError, match="No markdown documents"):
        load_documents(tmp_path)


def test_split_documents_respects_chunk_size():
    doc = Document(
        page_content="word " * 500,
        metadata={"source": "x", "title": "Demo"},
    )

    chunks = split_documents([doc], chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert all("start_index" in chunk.metadata for chunk in chunks)
    assert all(chunk.page_content.startswith("Demo\n\n") for chunk in chunks)


def test_with_title_header_prefixes_once():
    doc = Document(page_content="body text", metadata={"title": "Vector database"})
    headed = _with_title_header(doc)
    assert headed.page_content.startswith("Vector database\n\nbody text")
    # idempotent
    again = _with_title_header(headed)
    assert again.page_content.count("Vector database\n\n") == 1


def test_build_vector_store_uses_cosine_relevance(tmp_path, monkeypatch):
    import dataclasses

    from langchain_core.embeddings import DeterministicFakeEmbedding

    import rag.ingest as ingest
    from rag.config import get_settings

    data_dir = tmp_path / "kb"
    data_dir.mkdir()
    (data_dir / "a.md").write_text("# Alpha\n\nAlpha content about vectors.", encoding="utf-8")
    (data_dir / "b.md").write_text("# Beta\n\nBeta content about search.", encoding="utf-8")
    monkeypatch.setattr(ingest, "get_embeddings", lambda _s: DeterministicFakeEmbedding(size=16))
    settings = dataclasses.replace(
        get_settings("huggingface"), data_dir=data_dir, chroma_root=tmp_path / "chroma"
    )

    store = ingest.build_vector_store(settings)

    assert store._collection.metadata["hnsw:space"] == "cosine"
    scores = [s for _, s in store.similarity_search_with_relevance_scores("Alpha", k=2)]
    assert all(0.0 <= s <= 1.0 for s in scores)
