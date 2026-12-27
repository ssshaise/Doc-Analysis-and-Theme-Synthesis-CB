from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.core.services.hybrid_store import HybridVectorStore
from backend.app.main import create_app
from tests.test_query_pipeline import FakeEmbedder, FakeLLM


def _create_test_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        google_api_key="test-key",
        data_dir=str(tmp_path),
        persist_store=True,
    )
    store = HybridVectorStore(store_dir=cfg.store_dir, persist=True)
    app = create_app(
        app_settings=cfg,
        llm_provider=FakeLLM(),
        embedding_provider=FakeEmbedder(),
        store=store,
    )
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    client = _create_test_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["total_documents"] == 0


def test_upload_dedup_list_query_and_delete(tmp_path: Path) -> None:
    client = _create_test_client(tmp_path)

    # Upload a .txt file (previously silently skipped!) and a .md file.
    files = [
        ("files", ("../energy_a.txt", b"Utility solar costs fell by 30% in recent years.", "text/plain")),
        ("files", ("energy_b.md", b"# Storage\nGrid-scale battery storage stabilizes the grid.", "text/markdown")),
        ("files", ("ignored.exe", b"binary", "application/octet-stream")),
    ]
    upload_resp = client.post("/upload/", files=files)
    assert upload_resp.status_code == 200
    data = upload_resp.json()
    assert data["indexed_count"] == 2
    assert data["skipped_count"] == 1
    assert data["total_documents"] == 2

    # Ensure path traversal prefix was stripped.
    indexed_names = {r["filename"] for r in data["results"] if r["status"] == "indexed"}
    assert "energy_a.txt" in indexed_names
    assert all(".." not in name for name in indexed_names)

    # Re-uploading identical content should be marked duplicate, NOT duplicated.
    dup_resp = client.post(
        "/upload/",
        files=[("files", ("copy_of_energy.txt", b"Utility solar costs fell by 30% in recent years.", "text/plain"))],
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["results"][0]["status"] == "duplicate"
    assert dup_resp.json()["total_documents"] == 2

    # Query endpoint returns backward-compatible keys + Smart RAG trace.
    query_resp = client.post("/query/", json={"question": "How do solar costs interact with battery storage?"})
    assert query_resp.status_code == 200
    qdata = query_resp.json()
    assert "individual_answers" in qdata
    assert "synthesized_themes" in qdata
    assert "pipeline_trace" in qdata

    # Empty question returns HTTP 400 (not 500!).
    bad_q = client.post("/query/", json={"question": "   "})
    assert bad_q.status_code == 400

    # List & delete individual document.
    docs = client.get("/documents").json()["documents"]
    assert len(docs) == 2
    first_id = docs[0]["doc_id"]
    assert client.delete(f"/documents/{first_id}").status_code == 200
    assert client.get("/documents").json()["total_documents"] == 1

    # Clear all documents.
    assert client.delete("/documents").status_code == 200
    assert client.get("/documents").json()["total_documents"] == 0
