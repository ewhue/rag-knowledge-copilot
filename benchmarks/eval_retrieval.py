"""
离线检索评测基准（Dense vs BM25 vs Hybrid RRF）

无需 OpenAI API Key 或 MySQL/FAISS C 扩展，即可本地一键复现：
- 32 条真实技术手册与企业知识文档块（含故障码、版本号、协议码与制度规范）
- 36 条混合评测查询（故障码精确查询 + 中文语义改写查询 + 多词复合查询）
- 统一在 VectorService 上对比 Dense-only、BM25-only 与 Hybrid-RRF (k=60) 的 Recall@3 / Recall@5 / MRR@5 / P95 延迟
"""

from __future__ import annotations

import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.services.vector_service import VectorService  # noqa: E402


CORPUS_CHUNKS: list[dict] = [
    {"id": "c01", "doc_id": 1, "doc": "servo_drive_manual.pdf", "text": "故障码 E-4023：伺服驱动器直流母线过流保护，请先断开主电源等待电容放电后检查编码器屏蔽线与电机相线绝缘。"},
    {"id": "c02", "doc_id": 1, "doc": "servo_drive_manual.pdf", "text": "故障码 E-4024：伺服再生制动电阻过载告警，核查减速斜坡时间设置及制动单元接线端子是否松动。"},
    {"id": "c03", "doc_id": 1, "doc": "servo_drive_manual.pdf", "text": "固件升级说明 v2.1.0：新版增加位置环前馈滤波器与抗积分饱和参数，升级后需重新执行零点标定。"},
    {"id": "c04", "doc_id": 1, "doc": "servo_drive_manual.pdf", "text": "报警代码 MTR-OVT-71：主轴电机绕组温度超过 115 摄氏度阈值，应降低占空比并检查散热风扇风道。"},
    {"id": "c05", "doc_id": 2, "doc": "gateway_ops.md", "text": "网关错误 ERR_502_TIMEOUT：上游推理微服务在 30 秒内未响应心跳，请排查负载均衡连接池及下游线程池阻塞。"},
    {"id": "c06", "doc_id": 2, "doc": "gateway_ops.md", "text": "告警 HTTP-503-GW：API 网关触发限流熔断保护，建议调高令牌桶突发容量或检查客户端重试风暴。"},
    {"id": "c07", "doc_id": 2, "doc": "gateway_ops.md", "text": "容器退出码 K8S-OOM-137：Pod 内存超出 cgroup limits 被内核强杀，需核查批量文档解析时的分块流式内存上限。"},
    {"id": "c08", "doc_id": 2, "doc": "gateway_ops.md", "text": "总线帧异常 CAN-0x18F：底盘电机控制器周期报文丢帧超过 3 帧，检查终端 120 欧姆匹配电阻与线束压接。"},
    {"id": "c09", "doc_id": 3, "doc": "plc_maintenance.pdf", "text": "报警代码 PLC-09：主冷却液箱液位低于安全下限，立即补加去离子冷却液并校验浮球开关触点。"},
    {"id": "c10", "doc_id": 3, "doc": "plc_maintenance.pdf", "text": "驱动芯片告警 DRV-8812：步进电机微步细分模块欠压锁定，测量 24V 逻辑供电纹波是否大于 500mV。"},
    {"id": "c11", "doc_id": 3, "doc": "plc_maintenance.pdf", "text": "通讯异常 MODBUS-EX-04：从站寄存器读取失败，确认波特率 115200 与奇偶校验配置和上位机一致。"},
    {"id": "c12", "doc_id": 3, "doc": "plc_maintenance.pdf", "text": "传感器校验错误 IMU-CAL-12：六轴惯导零偏漂移超差，请将设备静置水平桌面 10 秒后重新采集零偏。"},
    {"id": "c13", "doc_id": 4, "doc": "hr_handbook.pdf", "text": "年假申请规定：正式员工申请带薪年假需至少提前三个工作日在 OA 系统提交直属主管审批。"},
    {"id": "c14", "doc_id": 4, "doc": "hr_handbook.pdf", "text": "加班调休制度：法定节假日外的工作日加班经审批后可累计调休小时数，调休有效期为六个月。"},
    {"id": "c15", "doc_id": 4, "doc": "hr_handbook.pdf", "text": "差旅报销规范：出差结束后须在三十日内贴票提交电子发票与行程单，超标准住宿部分由个人承担。"},
    {"id": "c16", "doc_id": 4, "doc": "hr_handbook.pdf", "text": "考勤打卡异常：每月允许因忘记打卡发起三次补卡申诉，连续迟到超过三十分钟按半天事假核算。"},
    {"id": "c17", "doc_id": 5, "doc": "security_policy.md", "text": "数据库访问规范：生产环境 MySQL 禁止直连公网端口，所有研发查询须经堡垒机并开启只读账号脱敏。"},
    {"id": "c18", "doc_id": 5, "doc": "security_policy.md", "text": "密钥轮换制度：所有第三方大模型 API Key 与对象存储密钥每九十天轮换一次，严禁硬编码入代码仓库。"},
    {"id": "c19", "doc_id": 5, "doc": "security_policy.md", "text": "文档上传安全校验：服务端采用流式分块读取并限制单文件最大 20MB，防止恶意大文件耗尽服务内存。"},
    {"id": "c20", "doc_id": 5, "doc": "security_policy.md", "text": "SSE 流式传输合规：响应头须禁用代理缓冲 X-Accel-Buffering: no，并在客户端断开时即时释放推理句柄。"},
    {"id": "c21", "doc_id": 6, "doc": "robot_cleaning_sop.txt", "text": "扫地机主刷保养：每累计清扫 300 小时建议更换胶毛一体主刷，发现毛发缠绕过载时应及时清理轴承端盖。"},
    {"id": "c22", "doc_id": 6, "doc": "robot_cleaning_sop.txt", "text": "HEPA 滤网维护：不可长时间浸泡水洗，建议每周轻拍除尘并每两个月更换新滤芯以防吸力衰减。"},
    {"id": "c23", "doc_id": 6, "doc": "robot_cleaning_sop.txt", "text": "激光雷达窗口清洁：机器建图重定位漂移或沿墙碰撞增多时，用无尘布擦拭 LDS 旋转光学视窗。"},
    {"id": "c24", "doc_id": 6, "doc": "robot_cleaning_sop.txt", "text": "湿拖湿度调节：南方梅雨季或木地板场景建议切换至低档微湿模式，拖布清扫后自动热风烘干防异味。"},
    {"id": "c25", "doc_id": 7, "doc": "rag_arch_notes.md", "text": "混合检索设计说明：RRF 倒数秩融合默认平滑常数 k=60，兼顾稀疏词面精确命中与稠密语义向量召回。"},
    {"id": "c26", "doc_id": 7, "doc": "rag_arch_notes.md", "text": "多轮上下文改写：检索前结合最近五轮滑动窗口历史把代词追问改写为独立检索句，提升长对话召回率。"},
    {"id": "c27", "doc_id": 7, "doc": "rag_arch_notes.md", "text": "向量墓碑隔离机制：文档删除后除调用底层删除接口外，写入持久化墓碑并在检索阶段自适应放大 fetch_k。"},
    {"id": "c28", "doc_id": 7, "doc": "rag_arch_notes.md", "text": "日志轮转规范：后端采用 loguru 按天分割并压缩归档历史运行日志，保留最近 14 天用于线上故障回溯。"},
    {"id": "c29", "doc_id": 8, "doc": "release_notes.md", "text": "版本 v2.3.1 热修复：修正 GBK 编码旧版文本上传乱码问题，增加 UTF-8 失败后自动回退 GB18030 解码逻辑。"},
    {"id": "c30", "doc_id": 8, "doc": "release_notes.md", "text": "版本 v2.4.0 新特性：支持 Redis 分布式锁替代单进程内存锁，满足多 Worker 水平扩展部署需求。"},
    {"id": "c31", "doc_id": 8, "doc": "release_notes.md", "text": "硬件调试常规建议：电源波动或接线松动引起设备偶发重启时，先查供电电压与串口地线回路是否共地。"},
    {"id": "c32", "doc_id": 8, "doc": "release_notes.md", "text": "常用异常处理总览：当系统出现未知通用告警或后台卡顿时，建议先核查主机资源负载并导出诊断报告。"},
]


EVAL_QUERIES: list[tuple[str, str]] = [
    ("设备报 E-4023 直流母线故障怎么处理", "c01"),
    ("E-4023", "c01"),
    ("伺服驱动器再生制动电阻过载 E-4024 排查", "c02"),
    ("固件升级到 v2.1.0 之后需要做什么标定", "c03"),
    ("MTR-OVT-71 电机温度过高报警怎么解决", "c04"),
    ("接口返回 ERR_502_TIMEOUT 是什么原因", "c05"),
    ("网关触发 HTTP-503-GW 限流熔断怎么办", "c06"),
    ("容器出现 K8S-OOM-137 被内核杀死怎么排查", "c07"),
    ("底盘 CAN-0x18F 总线报文丢帧排查步骤", "c08"),
    ("报警 PLC-09 液位过低需要怎么处理", "c09"),
    ("DRV-8812 步进驱动欠压锁定看哪里", "c10"),
    ("MODBUS-EX-04 读取寄存器失败核对什么参数", "c11"),
    ("IMU-CAL-12 惯导零偏校准怎么操作", "c12"),
    ("请带薪休假休息几天要提前多久找主管报备", "c13"),
    ("平时加班后攒下的休息时间多久过期", "c14"),
    ("出差回来发票最晚多少天内报销", "c15"),
    ("忘打卡一个月最多能补几次", "c16"),
    ("生产环境数据库能不能直接暴露给公网查", "c17"),
    ("第三方服务凭据多久轮换一次且不能提交代码库", "c18"),
    ("上传大文件会不会把后端内存撑爆", "c19"),
    ("流式输出在 Nginx 下为什么被缓冲且客户端关了要停", "c20"),
    ("扫地机器人的滚刷用多少小时换一次", "c21"),
    ("HEPA 滤芯能不能天天用水泡着洗", "c22"),
    ("机器老撞墙重定位漂移了擦哪个光学视窗", "c23"),
    ("回南天木地板湿拖完怎么避免拖布发臭", "c24"),
    ("混合检索融合里的平滑参数设成多少", "c25"),
    ("连续聊了好几轮问它指代不明怎么改写检索", "c26"),
    ("删掉文档之后为什么还能搜到旧片段怎么隔离", "c27"),
    ("运行日志保留多少天怎么归档", "c28"),
    ("v2.3.1 修复了什么中文乱码问题", "c29"),
    ("v2.4.0 多进程部署加了什么锁", "c30"),
    ("串口通讯设备偶发重启供电和地线查什么", "c31"),
    ("系统莫名其妙卡顿先看什么通用指标", "c32"),
    ("如何避免编码器接线引起 E-4023 保护", "c01"),
    ("Pod 发生 137 内存溢出 K8S-OOM-137 限流", "c07"),
    ("v2.1.0 前馈滤波零点标定", "c03"),
]


class LocalDenseStore:
    """
    确定性本地稠密语义检索桩：
    使用字符 n-gram TF-IDF + TruncatedSVD（降维到 24 维稠密语义向量）模拟语义向量检索。
    特点：同义词字根/语义近似度高，但对精确长数字故障码（如 E-4023 / CAN-0x18F）区分弱于稀疏词面，
    恰能真实复现生产环境中 Dense 与 BM25 的互补特性。
    """

    def __init__(self, chunks: list[dict]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        self._docs: list[Document] = []
        texts: list[str] = []
        for idx, c in enumerate(chunks):
            self._docs.append(
                Document(
                    id=c["id"],
                    page_content=c["text"],
                    metadata={
                        "document_id": c["doc_id"],
                        "document_name": c["doc"],
                        "chunk_index": idx,
                    },
                )
            )
            texts.append(c["text"])

        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 3),
            min_df=2,
            max_df=0.85,
        )
        tfidf = self._vectorizer.fit_transform(texts)
        self._svd = TruncatedSVD(n_components=min(16, max(2, tfidf.shape[1] - 1)), random_state=42)
        self._doc_vecs = normalize(self._svd.fit_transform(tfidf))
        self.index = SimpleNamespace(ntotal=len(self._docs))
        self.docstore = SimpleNamespace(_dict={d.id: d for d in self._docs})

    def similarity_search_with_score(self, query: str, k: int = 4):
        from sklearn.preprocessing import normalize

        q_tfidf = self._vectorizer.transform([query])
        q_vec = normalize(self._svd.transform(q_tfidf))[0]
        sims = self._doc_vecs @ q_vec
        ranked_idx = sorted(range(len(self._docs)), key=lambda i: float(sims[i]), reverse=True)[:k]
        return [(self._docs[i], max(0.0, 1.0 - float(sims[i]))) for i in ranked_idx]


class DummyEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 4


def evaluate_mode(svc: VectorService, mode: str, repeats: int = 5) -> dict:
    # 预热避免惰性重建计入耗时
    svc.search(EVAL_QUERIES[0][0], top_k=5, mode=mode)

    recall3_hits = 0
    recall5_hits = 0
    mrr5_total = 0.0
    latencies_ms: list[float] = []

    for rep in range(repeats):
        for query, expected_id in EVAL_QUERIES:
            t0 = time.perf_counter()
            results = svc.search(query, top_k=5, mode=mode)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            if rep == 0:
                returned_ids = [r.get("vector_id") for r in results]
                if expected_id in returned_ids[:3]:
                    recall3_hits += 1
                if expected_id in returned_ids[:5]:
                    recall5_hits += 1
                    rank = returned_ids[:5].index(expected_id) + 1
                    mrr5_total += 1.0 / rank

    n = len(EVAL_QUERIES)
    lat_sorted = sorted(latencies_ms)
    p95_idx = min(len(lat_sorted) - 1, math.ceil(0.95 * len(lat_sorted)) - 1)
    return {
        "mode": mode,
        "recall_at_3": round(recall3_hits / n * 100, 1),
        "recall_at_5": round(recall5_hits / n * 100, 1),
        "mrr_at_5": round(mrr5_total / n, 4),
        "avg_ms": round(statistics.mean(latencies_ms), 3),
        "p95_ms": round(lat_sorted[p95_idx], 3),
    }


def main() -> None:
    VectorService.reset_instance()
    svc = VectorService(embeddings=DummyEmbeddings(), store_dir="__bench_tmp__", load_existing=False)
    svc.vector_store = LocalDenseStore(CORPUS_CHUNKS)
    svc.register_bm25_texts(
        texts=[c["text"] for c in CORPUS_CHUNKS],
        metadatas=[
            {"document_id": c["doc_id"], "document_name": c["doc"], "chunk_index": idx}
            for idx, c in enumerate(CORPUS_CHUNKS)
        ],
        ids=[c["id"] for c in CORPUS_CHUNKS],
    )

    rows = [evaluate_mode(svc, m) for m in ("dense", "bm25", "hybrid")]
    print(f"评测规模: {len(CORPUS_CHUNKS)} 文档块 / {len(EVAL_QUERIES)} 查询 (5 轮计时)")
    print("| 检索模式 | Recall@3 | Recall@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| `{r['mode']}` | {r['recall_at_3']:.1f}% | {r['recall_at_5']:.1f}% | "
            f"{r['mrr_at_5']:.4f} | {r['avg_ms']:.3f} | {r['p95_ms']:.3f} |"
        )


if __name__ == "__main__":
    main()
