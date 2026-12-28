"""
补充离线单元测试：
- 前端 stream_chat_with_kb SSE 帧解析与异常容错
- 后端 /api/v1/chat/stream 正常流式与客户端断开早停止损
- DocumentService.process_document DB 提交失败时向量补偿回滚（无 PendingRollbackError）
- VectorService._save_bm25_corpus 原子写入（无 .tmp 残留）与惰性重建
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
from backend.models import Document
from backend.services.chat_service import ChatService
from backend.services.document_service import DocumentService
from backend.services.vector_service import VectorService
from frontend import utils as frontend_utils


def _make_memory_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, SessionLocal()


def test_frontend_stream_chat_with_kb_parses_sse_events():
    raw_lines = [
        'event: sources',
        'data: {"session_id": 7, "sources": [{"document_name": "a.md", "chunk_content": "hello", "relevance_score": 0.9}]}',
        '',
        'event: token',
        'data: {"content": "你好"}',
        '',
        'event: token',
        'data: {"content": "，世界"}',
        '',
        'event: done',
        'data: {"session_id": 7, "answer": "你好，世界", "response_time": 0.32}',
        '',
    ]

    class FakeResp:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self, decode_unicode=True):
            yield from raw_lines

    with patch.object(frontend_utils.requests, "post", return_value=FakeResp()) as mock_post:
        events = list(frontend_utils.stream_chat_with_kb("测试问题", session_id=7, top_k=3))

    assert mock_post.call_args.kwargs["stream"] is True
    assert [e["event"] for e in events] == ["sources", "token", "token", "done"]
    assert "".join(e["data"]["content"] for e in events if e["event"] == "token") == "你好，世界"
    assert events[-1]["data"]["response_time"] == 0.32


def test_frontend_stream_chat_with_kb_handles_http_error():
    class ErrorResp:
        status_code = 503
        text = "service unavailable"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def json(self):
            return {"detail": "后端繁忙"}

    with patch.object(frontend_utils.requests, "post", return_value=ErrorResp()):
        events = list(frontend_utils.stream_chat_with_kb("测试"))

    assert events == [{"event": "error", "data": {"message": "后端繁忙"}}]


def test_sse_stream_stops_when_client_disconnects(monkeypatch):
    engine, db = _make_memory_db()
    doc = Document(
        filename="manual.txt",
        file_type="txt",
        file_size=128,
        file_path="/tmp/manual.txt",
        chunk_count=1,
        status="completed",
    )
    db.add(doc)
    db.commit()

    yielded_tokens = []

    class TrackingLLM:
        def invoke(self, prompt_value):
            return SimpleNamespace(content="测试问题")

        def stream(self, prompt_value):
            for tok in ["chunk-1 ", "chunk-2 ", "chunk-3 ", "chunk-4"]:
                yielded_tokens.append(tok)
                yield SimpleNamespace(content=tok)

    class StubVec:
        def search(self, query, top_k=4, valid_document_ids=None):
            return [
                {
                    "content": "内容片段",
                    "document_name": "manual.txt",
                    "document_id": 1,
                    "chunk_index": 0,
                    "page_number": None,
                    "relevance_score": 0.9,
                }
            ]

    monkeypatch.setattr(
        "backend.routers.chat.ChatService",
        lambda session_db: ChatService(db=session_db, llm=TrackingLLM(), vector_service=StubVec()),
    )

    disconnect_calls = {"n": 0}

    async def fake_is_disconnected(self):
        disconnect_calls["n"] += 1
        # 第 1 个事件 (sources) 与第 2 个事件 (chunk-1) 允许发出，第 3 个起模拟客户端断开
        return disconnect_calls["n"] >= 3

    monkeypatch.setattr("fastapi.Request.is_disconnected", fake_is_disconnected)

    def _override_db():
        yield db

    app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(app)
        with client.stream("POST", "/api/v1/chat/stream", json={"question": "测试断连", "top_k": 1}) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())

        assert "chunk-1 " in body
        assert "chunk-3 " not in body
        assert "chunk-4" not in body
    finally:
        app.dependency_overrides.clear()
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_document_service_compensates_vectors_when_db_commit_fails(tmp_path, monkeypatch):
    engine, db = _make_memory_db()

    class StubVecStore:
        def __init__(self):
            self.added = []
            self.deleted = []

        def add_texts(self, texts, metadatas):
            self.added.append(len(texts))
            return [f"vec-{i}" for i in range(len(texts))]

        def delete_document_vectors(self, doc_id):
            self.deleted.append(doc_id)
            return 1

    stub_vec = StubVecStore()
    monkeypatch.setattr(VectorService, "get_instance", classmethod(lambda cls: stub_vec))

    settings = get_settings()
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "chunk_size", 40)
    monkeypatch.setattr(settings, "chunk_overlap", 5)

    try:
        svc = DocumentService(db)
        content = "故障码 E-4023 处理规范：先断电后检修编码器线路。".encode("utf-8")
        file_path = svc.save_uploaded_file("e4023.txt", content)
        doc = svc.create_document("e4023.txt", "txt", len(content), file_path)

        orig_commit = db.commit
        commit_count = {"n": 0}

        def flaky_commit():
            commit_count["n"] += 1
            if commit_count["n"] == 1:
                raise RuntimeError("simulated mysql commit failure")
            orig_commit()

        monkeypatch.setattr(db, "commit", flaky_commit)

        with pytest.raises(RuntimeError, match="simulated mysql commit failure"):
            svc.process_document(doc.id)

        assert stub_vec.added == [1]
        assert stub_vec.deleted == [doc.id]

        refreshed = svc.get_document(doc.id)
        assert refreshed is not None
        assert refreshed.status == "failed"
        assert "simulated mysql commit failure" in (refreshed.error_message or "")
    finally:
        VectorService.reset_instance()
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_atomic_bm25_save_and_lazy_rebuild(tmp_path):
    class DummyEmb:
        def embed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, text):
            return [0.1, 0.2]

    svc = VectorService(embeddings=DummyEmb(), store_dir=str(tmp_path), load_existing=False)
    svc.register_bm25_texts(
        texts=["故障码 E-4023 处理手册", "年假审批规定"],
        metadatas=[
            {"document_id": 1, "document_name": "a.txt", "chunk_index": 0},
            {"document_id": 2, "document_name": "b.txt", "chunk_index": 0},
        ],
    )
    assert svc._bm25_dirty is True
    svc._save_bm25_corpus()

    tmp_leftovers = list(Path(tmp_path).glob("*.tmp"))
    assert tmp_leftovers == []
    assert Path(svc._bm25_corpus_path).exists()

    # 首次查询自动触发惰性重建并清零脏标志
    hits = svc.search_bm25("E-4023", top_k=2)
    assert svc._bm25_dirty is False
    assert len(hits) == 1
    assert hits[0]["document_id"] == 1
