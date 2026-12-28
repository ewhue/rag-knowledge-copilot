"""
混合向量检索服务（FAISS 稠密检索 + BM25 稀疏检索 + RRF 融合）

核心能力：
1. 线程安全的双重检查锁定单例（VectorService.get_instance()）
2. FAISS 稠密语义检索（支持自适应扩展 fetch_k，防止已删除文档向量挤占有效结果）
3. BM25 稀疏词频检索（优先使用 rank_bm25 + jieba；缺失时自动回退至纯 Python 标准库 BM25Okapi + 中英文/技术编号正则与二元分词器）
4. Reciprocal Rank Fusion (RRF, k=60) 倒数秩融合检索，显著提升故障码、型号、专有名词等精确匹配排名
5. 严谨的文档向量删除与 ID 管理（支持 FAISS 原生 delete + 持久化 tombstone 墓碑过滤 + BM25 语料同步重建）
"""

from collections import Counter
import json
import logging
import math
import os
import re
import threading
import uuid
from typing import Any, Optional

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from backend.config import get_settings
from backend.utils.logger import logger

try:
    import jieba as _jieba
    _jieba.setLogLevel(logging.WARNING)
except ImportError:  # 零外部依赖兜底
    _jieba = None

try:
    from rank_bm25 import BM25Okapi as _ExternalBM25Okapi
except ImportError:  # 零外部依赖兜底
    _ExternalBM25Okapi = None


# 匹配字母数字、版本号、故障码等技术标识符（如 E-4023、ERR_502_TIMEOUT、v2.1.0）
_TECH_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./:][a-z0-9]+)+|[a-z0-9]+", re.IGNORECASE)
# 匹配连续中文字符片段
_CJK_SEGMENT_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_text(text: str, use_jieba: bool = True) -> list[str]:
    """
    中英文与技术编号混合分词器。

    - 对英文及技术编号（如 E-4023、ERR_502_TIMEOUT）保留完整小写词元及子词元，确保精确命中故障码。
    - 对中文文本优先使用 jieba 搜索引擎模式；若未安装 jieba（或显式关闭），
      使用纯 Python 标准库进行单字 + 二元（bigram）切分兜底。
    """
    if not text:
        return []

    tokens: list[str] = []
    lowered = text.lower()

    # 1. 提取英文词与技术编码（保留整体编码 + 拆分部件）
    for match in _TECH_TOKEN_RE.finditer(lowered):
        raw_token = match.group(0)
        tokens.append(raw_token)
        if any(sep in raw_token for sep in ("-", "_", ".", "/", ":")):
            sub_parts = [p for p in re.split(r"[-_./:]+", raw_token) if p]
            tokens.extend(sub_parts)

    # 2. 提取中文片段
    for match in _CJK_SEGMENT_RE.finditer(text):
        segment = match.group(0)
        if use_jieba and _jieba is not None:
            jieba_tokens = [t.strip() for t in _jieba.lcut_for_search(segment) if t.strip()]
            tokens.extend(jieba_tokens)
        else:
            # 纯 Python 兜底：标准中文二元（bigram）分词（单字片段保留单字，避免单字共现噪声）
            if len(segment) == 1:
                tokens.append(segment)
            else:
                for i in range(len(segment) - 1):
                    tokens.append(segment[i : i + 2])

    return tokens


class PurePythonBM25Okapi:
    """
    纯 Python 标准库实现的 Okapi BM25 检索器（零外部强依赖兜底）。

    采用非负平滑 IDF（log(1 + (N - df + 0.5) / (df + 0.5))），
    即使在小规模语料（如仅 1~2 条测试文本块）下也不会出现 IDF 退化为 0 的问题。
    """

    def __init__(
        self,
        corpus: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.corpus_size = len(corpus)
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_len: list[int] = []
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0

        if self.corpus_size == 0:
            return

        nd: Counter[str] = Counter()
        total_len = 0
        for doc in corpus:
            tf = Counter(doc)
            self.doc_freqs.append(tf)
            length = len(doc)
            self.doc_len.append(length)
            total_len += length
            for token in tf:
                nd[token] += 1

        self.avgdl = total_len / self.corpus_size
        for token, df in nd.items():
            self.idf[token] = math.log(1.0 + (self.corpus_size - df + 0.5) / (df + 0.5))

    def get_scores(self, query: list[str]) -> list[float]:
        """计算查询词列表对语料库各文档的 BM25 得分。"""
        if self.corpus_size == 0 or not query or self.avgdl <= 0:
            return [0.0] * self.corpus_size

        scores = [0.0] * self.corpus_size
        for q_token in query:
            idf = self.idf.get(q_token)
            if idf is None or idf <= 0:
                continue
            for idx, tf_map in enumerate(self.doc_freqs):
                freq = tf_map.get(q_token, 0)
                if freq == 0:
                    continue
                dl = self.doc_len[idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom
        return scores


def _result_dedup_key(item: dict) -> tuple:
    """生成跨检索器一致的去重键（确保 FAISS 与 BM25 命中的同一文本块能准确合并）。"""
    doc_id = item.get("document_id")
    if doc_id is not None:
        return ("chunk", doc_id, item.get("chunk_index", 0), item.get("content", ""))
    if item.get("vector_id"):
        return ("vid", str(item["vector_id"]))
    return ("content", item.get("content", ""))


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60,
    weights: Optional[list[float]] = None,
    top_k: Optional[int] = None,
) -> list[dict]:
    """
    Reciprocal Rank Fusion (RRF) 倒数秩融合算法。

    公式: RRF(d) = sum_{r} w_r / (k + rank_r(d))，其中 rank_r(d) 从 1 开始计数。

    Args:
        ranked_lists: 多个已按相关度降序排列的检索结果列表
        k: RRF 平滑常数，默认 60
        weights: 各检索列表权重，默认全为 1.0
        top_k: 可选截断返回条数

    Returns:
        按 rrf_score 降序排列的融合结果列表，包含 rrf_score 与归一化 relevance_score
    """
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights 长度必须与 ranked_lists 一致")

    max_theoretical_rrf = sum(w for w in weights if w > 0) / (k + 1) if k >= 0 else 1.0
    fused: dict[tuple, dict] = {}

    for list_idx, ranked_list in enumerate(ranked_lists):
        weight = weights[list_idx]
        if weight <= 0 or not ranked_list:
            continue

        seen_in_list: set[tuple] = set()
        rank = 0
        for item in ranked_list:
            key = _result_dedup_key(item)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            rank += 1

            rrf_contrib = weight / (k + rank)
            if key not in fused:
                entry = dict(item)
                entry["rrf_score"] = 0.0
                fused[key] = entry
            else:
                # 补充可能缺失的子字段（例如 BM25 补全 dense 结果的 bm25_score）
                for field in ("vector_id", "dense_score", "bm25_score", "page_number"):
                    if fused[key].get(field) is None and item.get(field) is not None:
                        fused[key][field] = item[field]

            fused[key]["rrf_score"] += rrf_contrib

    merged = list(fused.values())
    for entry in merged:
        score = entry["rrf_score"]
        entry["relevance_score"] = (
            round(min(1.0, score / max_theoretical_rrf), 4)
            if max_theoretical_rrf > 0
            else 0.0
        )

    merged.sort(
        key=lambda x: (
            x["rrf_score"],
            x.get("bm25_score") or 0.0,
            x.get("dense_score") or 0.0,
        ),
        reverse=True,
    )

    if top_k is not None:
        return merged[:top_k]
    return merged


class VectorService:
    """混合向量库管理（FAISS 稠密 + BM25 稀疏 + RRF 融合，线程安全单例）"""

    _instance: Optional["VectorService"] = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "VectorService":
        """
        获取 VectorService 单例（双重检查锁定，线程安全）。
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = VectorService()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """重置单例实例（主要用于测试隔离）。"""
        with cls._lock:
            cls._instance = None

    reciprocal_rank_fusion = staticmethod(reciprocal_rank_fusion)

    def __init__(
        self,
        embeddings: Optional[Any] = None,
        store_dir: Optional[str] = None,
        load_existing: bool = True,
    ):
        """初始化 Embedding 模型、FAISS 索引与 BM25 稀疏索引。"""
        settings = get_settings()

        if embeddings is not None:
            self.embeddings = embeddings
        else:
            self.embeddings = OpenAIEmbeddings(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                model=settings.embedding_model_name,
            )
            logger.info(
                "Embedding 模型已初始化: model='{}', base_url='{}'",
                settings.embedding_model_name, settings.openai_base_url,
            )

        self.store_dir = store_dir if store_dir is not None else settings.vector_store_dir
        self.default_rrf_k = getattr(settings, "hybrid_rrf_k", 60)
        self.vector_store: Optional[Any] = None
        self._write_lock = threading.Lock()

        # BM25 语料与已删除文档墓碑集合（vector_id -> record dict）
        self._records: dict[str, dict] = {}
        self._deleted_document_ids: set[int] = set()
        self._bm25_doc_ids: list[str] = []
        self._bm25_index_obj: Optional[Any] = None
        self._bm25_dirty: bool = False

        if load_existing:
            self._load_index()

    @property
    def _bm25_index(self) -> Optional[Any]:
        """惰性读取 BM25 索引：若存在未同步的写入/删除脏标志则按需重建。"""
        if self._bm25_dirty:
            self._rebuild_bm25_index()
        return self._bm25_index_obj

    @_bm25_index.setter
    def _bm25_index(self, value: Optional[Any]) -> None:
        self._bm25_index_obj = value
        self._bm25_dirty = False

    # ----------------------------------------------------------
    # 持久化路径辅助
    # ----------------------------------------------------------
    @property
    def _bm25_corpus_path(self) -> str:
        return os.path.join(self.store_dir, "bm25_corpus.json")

    # ----------------------------------------------------------
    # 加载与同步索引
    # ----------------------------------------------------------
    def _load_index(self) -> None:
        """从磁盘加载 FAISS 索引及 BM25 语料元数据（支持旧版索引自动回填）。"""
        index_path = os.path.join(self.store_dir, "index.faiss")
        if os.path.exists(index_path):
            try:
                self.vector_store = FAISS.load_local(
                    self.store_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                doc_count = self.vector_store.index.ntotal
                logger.info("FAISS 索引已从磁盘加载: {} 个向量", doc_count)
            except Exception as e:
                logger.error("FAISS 索引加载失败: {}，将创建新索引", str(e))
                self.vector_store = None
        else:
            logger.info("未找到已有 FAISS 索引，等待首次文档上传后创建")

        # 加载 BM25 语料与删除墓碑
        if os.path.exists(self._bm25_corpus_path):
            try:
                with open(self._bm25_corpus_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                self._records = payload.get("records", {})
                self._deleted_document_ids = set(payload.get("deleted_document_ids", []))
            except Exception as e:
                logger.warning("BM25 语料加载失败，尝试从 FAISS 重建: {}", str(e))
                self._records = {}
                self._deleted_document_ids = set()

        # 向后兼容：若已有 FAISS 索引但无 bm25_corpus.json，从 docstore 回填
        if not self._records and self.vector_store is not None:
            self._hydrate_records_from_docstore()

        self._rebuild_bm25_index()

    def _hydrate_records_from_docstore(self) -> None:
        """从现有 FAISS docstore 恢复文本块元数据以构建 BM25 索引。"""
        docstore = getattr(self.vector_store, "docstore", None)
        doc_dict = getattr(docstore, "_dict", None)
        if not isinstance(doc_dict, dict):
            return

        for vector_id, doc in doc_dict.items():
            meta = getattr(doc, "metadata", {}) or {}
            doc_id = meta.get("document_id")
            if doc_id in self._deleted_document_ids:
                continue
            self._records[str(vector_id)] = {
                "vector_id": str(vector_id),
                "content": getattr(doc, "page_content", ""),
                "document_id": doc_id,
                "document_name": meta.get("document_name", "未知"),
                "chunk_index": meta.get("chunk_index", 0),
                "page_number": meta.get("page_number"),
            }
        logger.info("已从 FAISS docstore 回填 {} 条 BM25 语料", len(self._records))

    def _refresh_bm25_doc_ids(self) -> None:
        """同步有效 BM25 文档 ID 列表并标记索引待惰性重建。"""
        self._bm25_doc_ids = [
            vid
            for vid, rec in self._records.items()
            if rec.get("document_id") is None
            or rec.get("document_id") not in self._deleted_document_ids
        ]
        self._bm25_dirty = True

    def _rebuild_bm25_index(self) -> None:
        """根据当前有效语料重新构建 BM25 稀疏检索索引。"""
        active_ids: list[str] = []
        tokenized_corpus: list[list[str]] = []

        for vid, rec in self._records.items():
            doc_id = rec.get("document_id")
            if doc_id is not None and doc_id in self._deleted_document_ids:
                continue
            tokens = tokenize_text(rec.get("content", ""))
            if not tokens:
                continue
            active_ids.append(vid)
            tokenized_corpus.append(tokens)

        self._bm25_doc_ids = active_ids
        if not tokenized_corpus:
            self._bm25_index_obj = None
            self._bm25_dirty = False
            return

        # 优先使用 rank_bm25；但在极小语料（<3条）或未安装时采用 PurePythonBM25Okapi 兜底
        if _ExternalBM25Okapi is not None and len(tokenized_corpus) >= 3:
            self._bm25_index_obj = _ExternalBM25Okapi(tokenized_corpus)
        else:
            self._bm25_index_obj = PurePythonBM25Okapi(tokenized_corpus)
        self._bm25_dirty = False

    def _save_index(self) -> None:
        """持久化 FAISS 索引与 BM25 语料元数据到磁盘。"""
        os.makedirs(self.store_dir, exist_ok=True)
        if self.vector_store is not None and hasattr(self.vector_store, "save_local"):
            self.vector_store.save_local(self.store_dir)
            logger.info("FAISS 索引已保存到: {}", self.store_dir)
        self._save_bm25_corpus()

    def _save_bm25_corpus(self) -> None:
        """使用临时文件 + os.replace 原子写入 BM25 语料与墓碑，防止半写损坏。"""
        os.makedirs(self.store_dir, exist_ok=True)
        payload = {
            "records": self._records,
            "deleted_document_ids": sorted(self._deleted_document_ids),
        }
        tmp_path = f"{self._bm25_corpus_path}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self._bm25_corpus_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    # ----------------------------------------------------------
    # 添加与删除文档向量
    # ----------------------------------------------------------
    def register_bm25_texts(
        self,
        texts: list[str],
        metadatas: list[dict],
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        """
        将文本块写入 BM25 语料并标记惰性重建（在下次检索时触发，避免批量写入重复分词）。
        """
        if not texts:
            return []

        assigned_ids = ids if ids is not None else [str(uuid.uuid4()) for _ in texts]
        for i, (vid, text) in enumerate(zip(assigned_ids, texts)):
            meta = metadatas[i] if i < len(metadatas) else {}
            doc_id = meta.get("document_id")
            if doc_id is not None and doc_id in self._deleted_document_ids:
                self._deleted_document_ids.discard(doc_id)

            self._records[str(vid)] = {
                "vector_id": str(vid),
                "content": text,
                "document_id": doc_id,
                "document_name": meta.get("document_name", "未知"),
                "chunk_index": meta.get("chunk_index", i),
                "page_number": meta.get("page_number"),
            }

        self._refresh_bm25_doc_ids()
        return assigned_ids

    def add_texts(
        self,
        texts: list[str],
        metadatas: list[dict],
    ) -> list[str]:
        """
        将文本列表向量化并同步写入 FAISS 索引与 BM25 语料索引。
        """
        if not texts:
            logger.warning("add_texts 收到空文本列表，跳过")
            return []

        ids = [str(uuid.uuid4()) for _ in texts]

        logger.info(
            "正在索引 {} 条文本（来自文档: '{}'）...",
            len(texts),
            metadatas[0].get("document_name", "未知") if metadatas else "未知",
        )

        with self._write_lock:
            if self.vector_store is None:
                self.vector_store = FAISS.from_texts(
                    texts=texts,
                    embedding=self.embeddings,
                    metadatas=metadatas,
                    ids=ids,
                )
                logger.info("FAISS 索引已创建，首批 {} 个向量", len(texts))
            else:
                self.vector_store.add_texts(
                    texts=texts,
                    metadatas=metadatas,
                    ids=ids,
                )
                logger.info(
                    "已追加 {} 个向量，索引总计 {} 个向量",
                    len(texts), self.total_vectors,
                )

            self.register_bm25_texts(texts=texts, metadatas=metadatas, ids=ids)
            self._save_index()

        return ids

    def delete_document_vectors(self, document_id: int) -> int:
        """
        按 document_id 严谨清理向量与稀疏语料：
        1. 将 document_id 加入持久化墓碑集合，彻底阻断陈旧向量被召回
        2. 从 BM25 语料中移除对应记录并重建稀疏索引
        3. 若底层 FAISS 支持 delete(ids)，同步物理移除向量并持久化
        """
        with self._write_lock:
            self._deleted_document_ids.add(document_id)

            to_remove = [
                vid for vid, rec in self._records.items()
                if rec.get("document_id") == document_id
            ]

            # 同步扫描 FAISS docstore，兜底捕获尚未纳入 _records 的历史向量 ID
            docstore = getattr(self.vector_store, "docstore", None)
            doc_dict = getattr(docstore, "_dict", None)
            if isinstance(doc_dict, dict):
                for vid, doc in doc_dict.items():
                    meta = getattr(doc, "metadata", {}) or {}
                    if meta.get("document_id") == document_id and str(vid) not in to_remove:
                        to_remove.append(str(vid))

            for vid in to_remove:
                self._records.pop(vid, None)

            if to_remove and self.vector_store is not None and hasattr(self.vector_store, "delete"):
                try:
                    self.vector_store.delete(to_remove)
                    logger.info("已从 FAISS 物理删除文档 id={} 的 {} 个向量", document_id, len(to_remove))
                except Exception as e:
                    logger.warning(
                        "FAISS 原生删除不支持或失败，已启用墓碑过滤兜底 (doc_id={}): {}",
                        document_id, str(e),
                    )

            self._refresh_bm25_doc_ids()
            self._save_index()

            logger.info(
                "文档向量清理完成: document_id={}, 清理条数={}",
                document_id, len(to_remove),
            )
            return len(to_remove)

    # ----------------------------------------------------------
    # 过滤判定与分路检索
    # ----------------------------------------------------------
    def _is_doc_allowed(
        self,
        doc_id: Any,
        valid_document_ids: Optional[set[int]],
    ) -> bool:
        """判断向量记录是否有效（未被删除且属于有效文档集合）。"""
        if doc_id is not None and doc_id in self._deleted_document_ids:
            return False
        if valid_document_ids is not None and doc_id not in valid_document_ids:
            return False
        return True

    def search_dense(
        self,
        query: str,
        top_k: int = 4,
        valid_document_ids: Optional[set[int]] = None,
    ) -> list[dict]:
        """
        FAISS 稠密向量检索，支持自适应放大 fetch_k 以消除已删除向量对有效结果的挤占。
        """
        if self.vector_store is None or top_k <= 0:
            return []
        if valid_document_ids is not None and len(valid_document_ids) == 0:
            return []

        index_obj = getattr(self.vector_store, "index", None)
        ntotal = getattr(index_obj, "ntotal", None)
        if ntotal is not None and ntotal <= 0:
            return []

        has_filter = valid_document_ids is not None or bool(self._deleted_document_ids)
        fetch_k = max(top_k * 4, 20) if has_filter else top_k
        if ntotal is not None:
            fetch_k = min(fetch_k, ntotal)

        formatted: list[dict] = []
        seen_keys: set[tuple] = set()

        while True:
            try:
                results = self.vector_store.similarity_search_with_score(
                    query=query,
                    k=fetch_k,
                )
            except Exception as e:
                logger.error("FAISS 检索失败: {}", str(e))
                return []

            formatted.clear()
            seen_keys.clear()
            for doc, distance in results:
                meta = getattr(doc, "metadata", {}) or {}
                doc_id = meta.get("document_id")
                if not self._is_doc_allowed(doc_id, valid_document_ids):
                    continue

                dense_score = round(1.0 / (1.0 + float(distance)), 4)
                item = {
                    "vector_id": getattr(doc, "id", None),
                    "content": doc.page_content,
                    "document_name": meta.get("document_name", "未知"),
                    "document_id": doc_id,
                    "chunk_index": meta.get("chunk_index", 0),
                    "page_number": meta.get("page_number"),
                    "dense_score": dense_score,
                    "relevance_score": dense_score,
                }
                key = _result_dedup_key(item)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                formatted.append(item)
                if len(formatted) >= top_k:
                    break

            # 若结果已满足 top_k，或无全量空间可继续扩张，则退出
            if len(formatted) >= top_k or ntotal is None or fetch_k >= ntotal:
                break
            fetch_k = min(ntotal, fetch_k * 2)

        return formatted

    def search_bm25(
        self,
        query: str,
        top_k: int = 4,
        valid_document_ids: Optional[set[int]] = None,
    ) -> list[dict]:
        """BM25 稀疏关键词检索。"""
        bm25_index = self._bm25_index
        if bm25_index is None or not self._bm25_doc_ids or top_k <= 0:
            return []
        if valid_document_ids is not None and len(valid_document_ids) == 0:
            return []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        scores = bm25_index.get_scores(query_tokens)
        scored_candidates: list[tuple[float, dict]] = []

        for vid, score in zip(self._bm25_doc_ids, scores):
            if score <= 0:
                continue
            rec = self._records.get(vid)
            if not rec:
                continue
            if not self._is_doc_allowed(rec.get("document_id"), valid_document_ids):
                continue
            scored_candidates.append((float(score), rec))

        scored_candidates.sort(key=lambda pair: pair[0], reverse=True)

        results: list[dict] = []
        max_score = scored_candidates[0][0] if scored_candidates else 1.0
        for score, rec in scored_candidates[:top_k]:
            norm_score = round(score / max_score, 4) if max_score > 0 else 0.0
            results.append({
                "vector_id": rec.get("vector_id"),
                "content": rec.get("content", ""),
                "document_name": rec.get("document_name", "未知"),
                "document_id": rec.get("document_id"),
                "chunk_index": rec.get("chunk_index", 0),
                "page_number": rec.get("page_number"),
                "bm25_score": round(score, 6),
                "relevance_score": norm_score,
            })
        return results

    def hybrid_search(
        self,
        query: str,
        top_k: int = 4,
        valid_document_ids: Optional[set[int]] = None,
        rrf_k: Optional[int] = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> list[dict]:
        """
        执行 BM25 稀疏检索 + FAISS 稠密检索的 RRF (k=60) 混合检索。
        """
        if top_k <= 0:
            return []
        if valid_document_ids is not None and len(valid_document_ids) == 0:
            return []

        k_val = self.default_rrf_k if rrf_k is None else rrf_k
        candidate_k = max(top_k * 3, 20)

        dense_results = self.search_dense(
            query=query,
            top_k=candidate_k,
            valid_document_ids=valid_document_ids,
        )
        bm25_results = self.search_bm25(
            query=query,
            top_k=candidate_k,
            valid_document_ids=valid_document_ids,
        )

        if not dense_results and not bm25_results:
            return []

        fused = reciprocal_rank_fusion(
            ranked_lists=[dense_results, bm25_results],
            k=k_val,
            weights=[dense_weight, bm25_weight],
            top_k=top_k,
        )

        logger.info(
            "混合检索完成: query='{}...', dense={}, bm25={}, rrf_fused={}",
            query[:30], len(dense_results), len(bm25_results), len(fused),
        )
        return fused

    # ----------------------------------------------------------
    # 统一对外检索入口（保持向后兼容，默认升级为 RRF 混合检索）
    # ----------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = 4,
        valid_document_ids: Optional[set[int]] = None,
        mode: str = "hybrid",
        rrf_k: Optional[int] = None,
    ) -> list[dict]:
        """
        统一检索入口（默认 mode='hybrid' 执行 BM25 + FAISS RRF 混合检索）。
        可选 mode: 'hybrid' | 'dense' | 'bm25'。
        """
        if mode == "dense":
            return self.search_dense(
                query=query,
                top_k=top_k,
                valid_document_ids=valid_document_ids,
            )
        if mode == "bm25":
            return self.search_bm25(
                query=query,
                top_k=top_k,
                valid_document_ids=valid_document_ids,
            )
        return self.hybrid_search(
            query=query,
            top_k=top_k,
            valid_document_ids=valid_document_ids,
            rrf_k=rrf_k,
        )

    # ----------------------------------------------------------
    # 索引状态
    # ----------------------------------------------------------
    @property
    def total_vectors(self) -> int:
        """当前索引中的向量总数（优先返回有效向量数）"""
        if self.vector_store is not None:
            index_obj = getattr(self.vector_store, "index", None)
            if index_obj is not None and hasattr(index_obj, "ntotal"):
                return int(index_obj.ntotal)
        return len(self._bm25_doc_ids)

    @property
    def is_ready(self) -> bool:
        """索引是否可用"""
        return self.total_vectors > 0 or len(self._bm25_doc_ids) > 0
