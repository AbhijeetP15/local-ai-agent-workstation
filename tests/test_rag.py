from workstation.rag import chunk_text


def test_chunking_respects_size_and_keeps_text():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    chunks = chunk_text(text, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 500 + 100 + 2 for c in chunks)
    assert "Paragraph 9" in chunks[-1]


def test_long_paragraph_is_split():
    assert len(chunk_text("x" * 2000, size=800, overlap=100)) >= 3


def test_ingest_and_query(kb):
    assert "docs/engineering_handbook.md" in kb.sources()
    top = kb.query("how much is the on-call stipend per week", k=2)
    assert top[0]["source"] == "docs/engineering_handbook.md"
    assert "$400" in " ".join(r["text"] for r in top)


def test_reingest_replaces_chunks(kb):
    before = kb.collection.count()
    kb.add_document("docs/engineering_handbook.md", "Short replacement.")
    assert kb.collection.count() < before
    assert kb.query("replacement", k=1)[0]["text"] == "Short replacement."
