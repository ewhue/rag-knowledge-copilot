"""
混合检索与 RRF 融合单元测试（完全离线可运行）

覆盖：
- 中英文/技术编号正则与二元分词器（含 jieba 与纯 Python 兜底路径）
- 纯 Python 标准库 BM25Okapi 零依赖兜底
- RRF（k=60）分数计算与故障码精准检索排名提升
- 文档删除后的向量清理、墓碑过滤与自适应 fetch_k 扩展
- 线程安全双重检查锁单例
"""

import concurrent.futures
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import backend.services.vector_service as vector_service_module
from backend.services.vector_service import (
    PurePythonBM25Okapi,
    VectorService,
    reciprocal_rank_fusion,
    tokenize_text,
)


class DummyEmbeddings:
    """离线测试用轻量 Embeddings 桩对象"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeDenseStore:
    """模拟 FAISS 向量库（无需本地安装 faiss C 扩展即可验证检索与删除路径）"""

    def __init__(self, doc_scores: list[tuple[Document, float]]):
        self._doc_scores = list(doc_scores)
        self.deleted_ids: list[str] = []
        self.docstore = SimpleNamespace(
            _dict={doc.id: doc for doc, _ in doc_scores if getattr(doc, "id", None)}
        )
        self.index = SimpleNamespace(ntotal=len(self._doc_scores))

    def similarity_search_with_score(self, query: str, k: int = 4):
        return self._doc_scores[:k]

    def delete(self, ids: list[str]):
        id_set = set(ids)
        self.deleted_ids.extend(ids)
        self._doc_scores = [
            (doc, score)
            for doc, score in self._doc_scores
            if getattr(doc, "id", None) not in id_set
        ]
        for vid in id_set:
            self.docstore._dict.pop(vid, None)
        self.index.ntotal = len(self._doc_scores)
        return True

    def save_local(self, folder_path: str):
        return None


@pytest.fixture(autouse=True)
def reset_vector_singleton():
    VectorService.reset_instance()
    yield
    VectorService.reset_instance()


def test_tokenize_preserves_technical_codes_and_chinese():
    text = "变频器出现故障码 E-4023 或 ERR_502_TIMEOUT，请升级固件 v2.1.0"

    # 纯 Python 兜底路径（正则 + 二元分词）
    fallback_tokens = tokenize_text(text, use_jieba=False)
    assert "e-4023" in fallback_tokens
    assert "4023" in fallback_tokens
    assert "err_502_timeout" in fallback_tokens
    assert "v2.1.0" in fallback_tokens
    assert "故障" in fallback_tokens
    assert "障码" in fallback_tokens

    # 默认路径（若安装了 jieba 则走 jieba，否则自动兜底）
    default_tokens = tokenize_text(text, use_jieba=True)
    assert "e-4023" in default_tokens
    assert "err_502_timeout" in default_tokens


def test_pure_python_bm25_fallback_ranking():
    docs = [
        "员工请假流程说明：年假需提前三个工作日提交审批。",
        "故障码 E-4023：主轴伺服驱动器过流保护，请检查编码器线缆。",
        "办公网络接入指南：访客 WiFi 密码每周一更新。",
    ]
    tokenized_docs = [tokenize_text(d, use_jieba=False) for d in docs]
    bm25 = PurePythonBM25Okapi(tokenized_docs)

    scores = bm25.get_scores(tokenize_text("E-4023 过流保护", use_jieba=False))
    assert len(scores) == 3
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]
    assert scores[0] == 0.0
    assert bm25.get_scores([]) == [0.0, 0.0, 0.0]


def test_vector_service_fallback_when_optional_deps_missing(tmp_path, monkeypatch):
    """验证即使未安装 rank_bm25 和 jieba，VectorService 也能正常完成 BM25 索引与检索"""
    monkeypatch.setattr(vector_service_module, "_ExternalBM25Okapi", None)
    monkeypatch.setattr(vector_service_module, "_jieba", None)

    svc = VectorService(
        embeddings=DummyEmbeddings(),
        store_dir=str(tmp_path),
        load_existing=False,
    )
    svc.register_bm25_texts(
        texts=[
            "报销流程规范：差旅发票须在 30 日内提交。",
            "报警代码 PLC-09 表示冷却液液位过低，需立即补液。",
            "会议室预约制度：提前半小时通过系统预定。",
        ],
        metadatas=[
            {"document_id": 1, "document_name": "finance.md", "chunk_index": 0},
            {"document_id": 2, "document_name": "manual.pdf", "chunk_index": 0},
            {"document_id": 3, "document_name": "admin.txt", "chunk_index": 0},
        ],
    )

    results = svc.search_bm25("PLC-09 报警如何处理", top_k=2)
    assert len(results) >= 1
    assert results[0]["document_id"] == 2
    assert "PLC-09" in results[0]["content"]


def test_reciprocal_rank_fusion_exact_math():
    dense_list = [
        {"document_id": 1, "chunk_index": 0, "content": "chunk-A", "dense_score": 0.90},
        {"document_id": 2, "chunk_index": 0, "content": "chunk-B", "dense_score": 0.85},
        {"document_id": 3, "chunk_index": 0, "content": "chunk-C", "dense_score": 0.70},
    ]
    bm25_list = [
        {"document_id": 3, "chunk_index": 0, "content": "chunk-C", "bm25_score": 8.4},
        {"document_id": 1, "chunk_index": 0, "content": "chunk-A", "bm25_score": 5.2},
    ]

    fused = reciprocal_rank_fusion([dense_list, bm25_list], k=60)
    by_content = {item["content"]: item for item in fused}

    assert by_content["chunk-A"]["rrf_score"] == pytest.approx(1.0 / 61 + 1.0 / 62)
    assert by_content["chunk-C"]["rrf_score"] == pytest.approx(1.0 / 63 + 1.0 / 61)
    assert by_content["chunk-B"]["rrf_score"] == pytest.approx(1.0 / 62)

    # chunk-A (1/61 + 1/62) > chunk-C (1/63 + 1/61) > chunk-B (1/62)
    assert [item["content"] for item in fused] == ["chunk-A", "chunk-C", "chunk-B"]
    assert 0.0 < fused[0]["relevance_score"] <= 1.0


def test_hybrid_search_boosts_fault_code_ranking(tmp_path):
    """验证稠密检索中故障码排名靠后时，BM25 + RRF 混合检索能将其精准提升至首位"""
    svc = VectorService(
        embeddings=DummyEmbeddings(),
        store_dir=str(tmp_path),
        load_existing=False,
    )

    chunks = [
        ("v1", 1, 0, "常规异常排查建议：出现卡顿无响应时可先重启控制面板并检查供电。", 0.15),
        ("v2", 1, 1, "日常巡检记录表包含温度、湿度和电压三项指标。", 0.25),
        ("v3", 2, 0, "故障码 E-4023：伺服驱动器直流母线过流保护，检查编码器接线。", 0.45),
        ("v4", 3, 0, "常见告警汇总包含电源欠压、风扇堵转等通用描述。", 0.65),
    ]

    svc.vector_store = FakeDenseStore([
        (
            Document(
                id=vid,
                page_content=text,
                metadata={"document_id": doc_id, "document_name": f"doc_{doc_id}.pdf", "chunk_index": cidx},
            ),
            dist,
        )
        for vid, doc_id, cidx, text, dist in chunks
    ])
    svc.register_bm25_texts(
        texts=[text for _, _, _, text, _ in chunks],
        metadatas=[
            {"document_id": doc_id, "document_name": f"doc_{doc_id}.pdf", "chunk_index": cidx}
            for _, doc_id, cidx, _, _ in chunks
        ],
        ids=[vid for vid, _, _, _, _ in chunks],
    )

    query = "设备报 E-4023 过流保护如何处理"

    # 纯稠密检索时 E-4023 仅排第 3
    dense_only = svc.search(query, top_k=3, mode="dense")
    assert dense_only[0]["content"].startswith("常规异常排查建议")
    assert dense_only[2]["vector_id"] == "v3"

    # RRF 混合检索后，BM25 第 1 + Dense 第 3 融合为最高 RRF 分数，精准跃升至第 1 名
    hybrid = svc.search(query, top_k=3, mode="hybrid", rrf_k=60)
    assert hybrid[0]["vector_id"] == "v3"
    assert "E-4023" in hybrid[0]["content"]
    assert hybrid[0]["rrf_score"] == pytest.approx(1.0 / 61 + 1.0 / 63)


def test_delete_document_vectors_and_adaptive_filtering(tmp_path):
    """验证删除文档后物理清理/墓碑隔离与自适应 fetch_k 扩容，避免陈旧向量挤占有效结果"""
    svc = VectorService(
        embeddings=DummyEmbeddings(),
        store_dir=str(tmp_path),
        load_existing=False,
    )

    # 前 5 条均为 doc_id=1（距离更近），第 6~7 条为 doc_id=2
    dense_entries = [
        (
            Document(
                id=f"d1-{i}",
                page_content=f"旧文档片段 {i} 故障码 OLD-{i}",
                metadata={"document_id": 1, "document_name": "old.txt", "chunk_index": i},
            ),
            0.05 + i * 0.01,
        )
        for i in range(5)
    ] + [
        (
            Document(
                id="d2-0",
                page_content="新文档：E-4023 标准处理 SOP 流程",
                metadata={"document_id": 2, "document_name": "new.txt", "chunk_index": 0},
            ),
            0.50,
        ),
        (
            Document(
                id="d2-1",
                page_content="新文档：补充安全检查条目",
                metadata={"document_id": 2, "document_name": "new.txt", "chunk_index": 1},
            ),
            0.60,
        ),
    ]

    svc.vector_store = FakeDenseStore(dense_entries)
    svc.register_bm25_texts(
        texts=[doc.page_content for doc, _ in dense_entries],
        metadatas=[doc.metadata for doc, _ in dense_entries],
        ids=[doc.id for doc, _ in dense_entries],
    )

    # 1) 未物理删除前通过 valid_document_ids={2} 过滤，仍应完整召回 doc_id=2 的两条
    filtered = svc.search_dense("SOP", top_k=2, valid_document_ids={2})
    assert [r["document_id"] for r in filtered] == [2, 2]

    # 2) 空有效集合立即返回空
    assert svc.search("SOP", top_k=2, valid_document_ids=set()) == []

    # 3) 执行物理删除 + 墓碑标记 doc_id=1
    removed = svc.delete_document_vectors(1)
    assert removed == 5
    assert 1 in svc._deleted_document_ids
    assert set(svc.vector_store.deleted_ids) == {f"d1-{i}" for i in range(5)}

    # 即使不传 valid_document_ids，doc_id=1 也不会出现在混合检索或 BM25 中
    after_delete = svc.search("OLD-0 E-4023", top_k=4)
    assert all(r["document_id"] == 2 for r in after_delete)


def test_vector_service_double_checked_singleton(tmp_path, monkeypatch):
    """验证多线程并发下 VectorService.get_instance() 返回同一单例实例"""
    monkeypatch.setenv("VECTOR_STORE_DIR", str(tmp_path))
    from backend.config import get_settings
    get_settings.cache_clear()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            instances = list(pool.map(lambda _: VectorService.get_instance(), range(6)))
        assert len({id(inst) for inst in instances}) == 1
    finally:
        get_settings.cache_clear()
