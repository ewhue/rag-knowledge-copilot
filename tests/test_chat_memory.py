"""
多轮对话记忆、上下文问题改写、SSE 流式接口及文件上传校验测试（完全离线可运行）

使用 SQLite 内存库 + 轻量 LLM/检索桩对象隔离 MySQL 与 OpenAI 网络依赖。
"""

from datetime import datetime, timedelta
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
from backend.models import ChatMessage, ChatSession, Document
from backend.services.chat_service import ChatService


class StubLLM:
    """记录每次 Prompt 调用的轻量离线 LLM 桩对象"""

    def __init__(self, rewrite_reply: str = "年假需要提前几天申请？", stream_chunks=None):
        self.rewrite_reply = rewrite_reply
        self.stream_chunks = stream_chunks or ["需要提前 ", "3 个工作日", " 提交审批。"]
        self.calls: list[list] = []

    def _messages_of(self, prompt_value):
        if hasattr(prompt_value, "to_messages"):
            return prompt_value.to_messages()
        return list(prompt_value)

    def invoke(self, prompt_value):
        messages = self._messages_of(prompt_value)
        self.calls.append(messages)
        system_content = messages[0].content if messages else ""
        if "检索问题改写助手" in system_content:
            return SimpleNamespace(content=self.rewrite_reply)
        return SimpleNamespace(content="".join(self.stream_chunks))

    def stream(self, prompt_value):
        messages = self._messages_of(prompt_value)
        self.calls.append(messages)
        for chunk in self.stream_chunks:
            yield SimpleNamespace(content=chunk)


class FailingRewriteLLM(StubLLM):
    """模拟问题改写阶段网络异常，验证降级回原问题的容错能力"""

    def invoke(self, prompt_value):
        messages = self._messages_of(prompt_value)
        self.calls.append(messages)
        system_content = messages[0].content if messages else ""
        if "检索问题改写助手" in system_content:
            raise RuntimeError("simulated rewrite timeout")
        return SimpleNamespace(content="降级后的正常回答")


class StubVectorService:
    """记录查询词与有效文档过滤集合的轻量检索桩对象"""

    def __init__(self, results=None):
        self.queries: list[tuple[str, int, set[int] | None]] = []
        self.results = results or [
            {
                "content": "公司年假规定：员工申请年假需至少提前 3 个工作日提交 OA 审批。",
                "document_name": "员工手册.pdf",
                "document_id": 1,
                "chunk_index": 0,
                "page_number": 4,
                "relevance_score": 0.95,
            }
        ]

    def search(self, query: str, top_k: int = 4, valid_document_ids=None):
        self.queries.append((query, top_k, valid_document_ids))
        return self.results[:top_k]


@pytest.fixture()
def db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _seed_completed_doc(db):
    doc = Document(
        filename="员工手册.pdf",
        file_type="pdf",
        file_size=1024,
        file_path="/tmp/员工手册.pdf",
        chunk_count=1,
        status="completed",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def test_sliding_window_history_limit_and_chronological_order(db_session):
    sess = ChatSession(title="长对话窗口测试")
    db_session.add(sess)
    db_session.commit()
    db_session.refresh(sess)

    base_time = datetime(2026, 1, 1, 12, 0, 0)
    for i in range(1, 9):
        db_session.add(
            ChatMessage(
                session_id=sess.id,
                question=f"问题{i}",
                answer=f"回答{i}_" + ("详细内容" * 10),
                created_at=base_time + timedelta(seconds=i),
            )
        )
    db_session.commit()

    svc = ChatService(
        db=db_session,
        llm=StubLLM(),
        vector_service=StubVectorService(),
        history_window=5,
    )

    recent = svc.get_recent_history(sess.id)
    assert [m.question for m in recent] == ["问题4", "问题5", "问题6", "问题7", "问题8"]

    lc_messages = svc.format_chat_history(recent, max_answer_chars=12)
    assert len(lc_messages) == 10
    assert lc_messages[0].type == "human"
    assert lc_messages[0].content == "问题4"
    assert lc_messages[1].type == "ai"
    assert lc_messages[1].content.endswith("...")
    assert len(lc_messages[1].content) == 15  # 12 + len("...")

    history_text = svc.format_history_text(recent[:1], max_answer_chars=8)
    assert "用户: 问题4" in history_text
    assert "助手: 回答4_" in history_text


def test_contextual_query_rewrite_and_history_injection(db_session):
    doc = _seed_completed_doc(db_session)
    llm = StubLLM(rewrite_reply="年假需要提前几天申请？")
    vec = StubVectorService()
    svc = ChatService(db=db_session, llm=llm, vector_service=vec, history_window=5)

    # 第 1 轮：无历史，不触发改写，直接检索原问题
    res1 = svc.ask(question="公司年假制度是怎么规定的？", top_k=2)
    assert len(llm.calls) == 1
    assert vec.queries[0] == ("公司年假制度是怎么规定的？", 2, {doc.id})
    assert res1["rewritten_query"] == "公司年假制度是怎么规定的？"

    # 第 2 轮：存在历史，先改写代词追问，再注入历史生成回答
    res2 = svc.ask(
        question="它需要提前几天申请？",
        session_id=res1["session_id"],
        top_k=2,
    )
    # 1次改写 + 1次生成
    assert len(llm.calls) == 3
    assert res2["rewritten_query"] == "年假需要提前几天申请？"
    assert vec.queries[1][0] == "年假需要提前几天申请？"

    # 检查最终问答 Prompt 中是否已真实注入第 1 轮 Human/AI 消息
    qa_prompt_messages = llm.calls[2]
    contents = [m.content for m in qa_prompt_messages]
    assert "公司年假制度是怎么规定的？" in contents
    assert any("提交审批" in c for c in contents)
    assert contents[-1] == "它需要提前几天申请？"


def test_query_rewrite_fallback_on_llm_error(db_session):
    _seed_completed_doc(db_session)
    sess = ChatSession(title="改写降级测试")
    db_session.add(sess)
    db_session.commit()
    db_session.refresh(sess)
    db_session.add(ChatMessage(session_id=sess.id, question="之前问过请假", answer="好的"))
    db_session.commit()

    vec = StubVectorService()
    svc = ChatService(db=db_session, llm=FailingRewriteLLM(), vector_service=vec)

    result = svc.ask(question="那加班调休呢？", session_id=sess.id)
    assert result["rewritten_query"] == "那加班调休呢？"
    assert vec.queries[0][0] == "那加班调休呢？"
    assert result["answer"] == "降级后的正常回答"


def test_api_chat_and_sse_stream_endpoints(db_session, monkeypatch):
    _seed_completed_doc(db_session)
    stub_llm = StubLLM(stream_chunks=["请提前 ", "3 个工作日 ", "提交。"])
    stub_vec = StubVectorService()

    # 让路由层创建的 ChatService 使用离线桩对象
    monkeypatch.setattr(
        "backend.routers.chat.ChatService",
        lambda db: ChatService(db=db, llm=stub_llm, vector_service=stub_vec),
    )

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        client = TestClient(app)

        # 1) 同步问答接口
        resp = client.post("/api/v1/chat", json={"question": "年假怎么请？", "top_k": 2})
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 200
        session_id = body["data"]["session_id"]

        # 2) SSE 流式接口（先返回溯源片段再流式输出内容）
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"question": "需要提前几天？", "session_id": session_id, "top_k": 2},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            assert "text/event-stream" in stream_resp.headers["content-type"]
            raw_text = "".join(stream_resp.iter_text())

        events = []
        for block in [b.strip() for b in raw_text.split("\n\n") if b.strip()]:
            lines = block.splitlines()
            ev_name = lines[0].replace("event:", "").strip()
            ev_data = json.loads(lines[1].replace("data:", "", 1).strip())
            events.append((ev_name, ev_data))

        assert events[0][0] == "sources"
        assert len(events[0][1]["sources"]) == 1
        assert events[0][1]["rewritten_query"] == "年假需要提前几天申请？"

        token_events = [d["content"] for name, d in events if name == "token"]
        assert "".join(token_events) == "请提前 3 个工作日 提交。"

        assert events[-1][0] == "done"
        assert events[-1][1]["answer"] == "请提前 3 个工作日 提交。"
        assert db_session.query(ChatMessage).filter(ChatMessage.session_id == session_id).count() == 2

        # 3) 不存在的会话返回 404
        not_found = client.post(
            "/api/v1/chat/stream",
            json={"question": "你好", "session_id": 99999},
        )
        assert not_found.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_upload_endpoint_rejects_oversized_and_invalid_files(db_session, monkeypatch):
    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    settings = get_settings()
    monkeypatch.setattr(settings, "max_upload_size_mb", 1)

    try:
        client = TestClient(app)

        # 不支持的文件扩展名 -> 400
        bad_ext = client.post(
            "/api/v1/documents/upload",
            files={"file": ("malware.exe", b"binary", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        # 空文件 -> 400
        empty_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert empty_resp.status_code == 400

        # 超过上限（1MB）-> 413 防 OOM
        oversized_payload = b"a" * (1024 * 1024 + 128)
        too_large = client.post(
            "/api/v1/documents/upload",
            files={"file": ("big.txt", oversized_payload, "text/plain")},
        )
        assert too_large.status_code == 413
    finally:
        app.dependency_overrides.clear()
