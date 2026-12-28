# 🤖 RAG Knowledge Copilot

**基于混合检索（BM25 + FAISS RRF）与多轮记忆的企业知识库问答系统**

> Upload docs → Auto parse, chunk & dual-index → Contextual rewrite & Hybrid RRF search → SSE streamed cited answers  
> 上传文档 → 自动解析切分并构建稠密+稀疏双路索引 → 多轮上下文改写与混合检索 → SSE 流式输出带溯源回答

---

## ✨ 功能特性

| 功能 | 说明 |
|------|------|
| 📤 **文档上传与防护** | 支持 PDF、TXT、Markdown（UTF-8/GBK 自动兼容），流式分块校验 **20MB 上限防 OOM** |
| 🔄 **全自动处理流水线** | 解析 → 文本切分 → OpenAI Embedding 向量化入库 FAISS + 同步更新 BM25 语料索引 |
| 🔍 **RRF 混合检索** | **FAISS 稠密检索 + BM25 稀疏检索 + RRF（`k=60`）融合**，故障码/型号等精确词排名显著提升；内置纯 Python 标准库 BM25 与二元分词零依赖兜底 |
| 🧠 **真多轮对话记忆** | 从 MySQL 读取同一会话最近 N 轮（默认 5 轮）`ChatMessage` 滑动窗口历史，先执行 **Contextual Query Rewrite** 改写追问，再注入 `chat_history` 生成回答 |
| ⚡ **SSE 流式问答** | 端到端真流式打通：`POST /api/v1/chat/stream` 先下发 `sources` 再流式吐出 `token` 与 `done`（含 `request.is_disconnected()` 断连止损），Streamlit 前端实时渲染并统计 **TTFT（首字延迟）与总耗时** |
| 🛡️ **事务与写入保护** | `DocumentService` 对 DB 提交失败执行向量索引补偿回滚；`bm25_corpus.json` 采用临时文件 + `os.replace` 原子写与脏标志惰性重建 |
| 📊 **可复现检索评测** | 新增 `benchmarks/eval_retrieval.py` 离线评测脚本，量化对比 `dense` / `bm25` / `hybrid (RRF k=60)` 的 Recall@3/5、MRR@5 与 P95 延迟 |
| 🗑️ **严谨的向量隔离** | 删除文档时同步执行 MySQL 级联清理、BM25 语料重建、FAISS 删除与持久化墓碑过滤，自适应扩容 `fetch_k` 避免陈旧向量挤占有效结果 |
| 🐳 **生产/开发分离部署** | 干净的生产态 `docker-compose.yml` 与热重载开发态 `docker-compose.dev.yml` 分离 |

---

## 🛠️ 技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| 前端 | **Streamlit** | 聊天界面、文档管理界面 |
| 后端 | **FastAPI** | REST API & SSE 流式接口（同步阻塞 IO 与线程池规范隔离） |
| AI 框架 | **LangChain** | 文档加载、文本切分、LCEL 多轮 RAG Chain |
| 大模型 | **OpenAI GPT** | 上下文问题改写与流式问答生成（兼容 OpenAI 接口格式模型） |
| 混合检索 | **FAISS + BM25 + RRF** | 稠密语义检索 + 稀疏关键词检索（`rank_bm25`/`jieba` + 纯标准库兜底） |
| 数据库 | **MySQL 8.0** | 文档元数据、文本块、多轮会话与消息持久化 |
| 测试 | **pytest** | 完全离线的单元与 API 测试（SQLite 内存库 + 轻量桩对象） |
| 部署 | **Docker + Compose** | 生产态与开发态容器化部署 |
| Python | **3.11 / 3.12** | 运行环境 |

---

## 📁 项目结构

```
rag-knowledge-copilot/
│
├── backend/                        # FastAPI 后端
│   ├── __init__.py
│   ├── main.py                     # 🚀 入口: 注册路由、CORS、生命周期
│   ├── config.py                   # ⚙️ 配置管理: pydantic-settings（含窗口大小/上传上限/RRF k）
│   ├── database.py                 # 🗄️ 数据库: SQLAlchemy 连接池、重试、依赖注入
│   ├── models.py                   # 📊 ORM: documents / chunks / sessions / messages
│   ├── schemas.py                  # 📐 Pydantic: 请求校验 & 响应序列化
│   │
│   ├── routers/                    # 🌐 API 路由
│   │   ├── documents.py            #   上传（20MB 防 OOM 校验）/ 列表 / 详情 / 删除 / 统计
│   │   └── chat.py                 #   RAG问答 / SSE流式问答(/stream) / 会话管理
│   │
│   ├── services/                   # 🧠 业务逻辑层
│   │   ├── document_service.py     #   文档 CRUD + 解析切分流水线 + 删除联动清理
│   │   ├── vector_service.py       #   FAISS + BM25 + RRF(k=60) 混合检索 + 墓碑过滤（线程安全单例）
│   │   └── chat_service.py         #   滑动窗口记忆 + Contextual Query Rewrite + 流式生成
│   │
│   └── utils/                      # 🔧 工具
│       ├── file_parser.py          #   PDF/TXT/MD 文件解析器（UTF-8/GBK 自动回退）
│       └── logger.py               #   loguru 日志（控制台彩色 + 文件轮转）
│
├── frontend/                       # Streamlit 前端
│   ├── app.py                      # 🏠 首页: 状态面板、统计、导航
│   ├── utils.py                    # 🔗 API 调用封装
│   └── pages/
│       ├── 1_💬_Chat.py            # 💬 聊天: 会话管理、引用来源展示
│       └── 2_📄_Documents.py       # 📄 文档: 上传、列表、删除
│
├── benchmarks/
│   └── eval_retrieval.py           # 📊 离线检索基准评测 (Dense vs BM25 vs RRF)
├── tests/                          # 🧪 离线单元测试套件 (23 项通过)
│   ├── conftest.py
│   ├── test_hybrid_rrf.py          #   RRF 分数融合、故障码检索提升、删除过滤、BM25 兜底
│   ├── test_chat_memory.py         #   滑动窗口记忆、问题改写、SSE 事件顺序、上传大小限制
│   ├── test_file_parser.py         #   TXT/MD/GBK/PDF 解析、分块边界、文档流水线
│   └── test_sse_and_compensation.py#   前端 SSE 解析、断连止损、DB-向量补偿回滚、原子持久化
│
├── scripts/
│   └── init_db.sql                 # 建库建表 SQL (4 张表)
│
├── .env.example                    # 环境变量模板
├── .gitignore
├── .dockerignore
├── requirements.txt                # Python 依赖
├── Dockerfile
├── docker-compose.yml              # 生产环境 Compose（无 --reload 与源码挂载）
├── docker-compose.dev.yml          # 开发环境覆盖配置（--reload + 源码挂载）
└── README.md                       # 📖 项目说明
```

---

## ⚙️ 环境变量说明

将 `.env.example` 复制为 `.env` 并填入实际值：

```bash
cp .env.example .env    # Linux/Mac
copy .env.example .env  # Windows
```

| 变量 | 说明 | 默认值 | 必填 |
|------|------|--------|------|
| `OPENAI_API_KEY` | OpenAI API 密钥 | — | ✅ |
| `OPENAI_BASE_URL` | OpenAI API 地址（可填代理地址） | `https://api.openai.com/v1` | |
| `LLM_MODEL_NAME` | 聊天模型名称 | `gpt-3.5-turbo` | |
| `EMBEDDING_MODEL_NAME` | 嵌入模型名称 | `text-embedding-ada-002` | |
| `MYSQL_HOST` | MySQL 地址（Docker 中用 `mysql`，本地用 `localhost`） | `mysql` | |
| `MYSQL_PORT` | MySQL 端口 | `3306` | |
| `MYSQL_USER` | MySQL 用户名 | `root` | |
| `MYSQL_PASSWORD` | MySQL 密码 | `kb_copilot_2026` | |
| `MYSQL_DATABASE` | 数据库名 | `kb_copilot` | |
| `CHUNK_SIZE` | 文本切分大小（字符数） | `500` | |
| `CHUNK_OVERLAP` | 切分重叠字符数 | `50` | |
| `RETRIEVER_TOP_K` | 检索返回的文档块数量 | `4` | |
| `HYBRID_RRF_K` | BM25 + FAISS RRF 融合平滑常数 | `60` | |
| `CHAT_HISTORY_WINDOW` | 多轮对话滑动窗口保留轮数 | `5` | |
| `MAX_UPLOAD_SIZE_MB` | 单文件上传大小上限（MB） | `20` | |
| `LOG_LEVEL` | 日志级别 | `INFO` | |

---

## 🚀 快速启动

### 方式一：Docker 部署（生产 & 开发分离）

```bash
# 1. 克隆项目并配置环境变量
git clone https://github.com/ewhue/rag-knowledge-copilot.git
cd rag-knowledge-copilot
cp .env.example .env   # Windows 可用 copy .env.example .env，填入 OPENAI_API_KEY

# 2. 生产模式启动（后台运行，无源码挂载与 --reload）
docker compose up -d --build

# 3. 开发模式启动（启用热重载 --reload 与本地源码挂载）
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

- 前端界面：http://localhost:8501
- API 文档：http://localhost:8000/docs

### 方式二：本地开发

```bash
# 1. 创建并激活虚拟环境
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置 .env（本地开发设置 MYSQL_HOST=localhost）并初始化 MySQL
mysql -u root -p < scripts/init_db.sql

# 4. 启动后端与前端
python -m backend.main
# 新终端启动前端:
cd frontend && streamlit run app.py
```

---

## 🧪 本地单元测试（完全离线）

项目测试套件使用 SQLite 内存数据库与轻量桩对象隔离 MySQL、FAISS C 扩展及 OpenAI 网络调用，无需 API Key 或 Docker 即可在本地直接运行：

```bash
# 语法编译检查
python -m py_compile backend/config.py backend/schemas.py backend/routers/chat.py backend/routers/documents.py backend/services/chat_service.py backend/services/vector_service.py backend/services/document_service.py

# 运行完整单元测试（23 项全离线通过）
python -m pytest -v

# 运行检索评测基准（Dense vs BM25 vs Hybrid RRF）
python benchmarks/eval_retrieval.py
```

---

## 📊 离线检索评测基准（`benchmarks/eval_retrieval.py`）

在 32 条技术手册/企业规范文档块与 36 条混合查询（含 `E-4023`、`ERR_502_TIMEOUT`、`CAN-0x18F`、`v2.1.0` 等精确技术编码及中文语义改写问句）上通过 `VectorService` 本地实测（5 轮计时；离线 `LocalDenseStore` 采用 `min_df=2` 字符 TF-IDF + 16 维 SVD 模拟语义近似向量）：

| 检索模式 | Recall@3 | Recall@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | 77.8% | 77.8% | 0.6759 | 0.945 | 1.124 |
| `bm25` | 100.0% | 100.0% | 1.0000 | 0.129 | 0.209 |
| `hybrid` (`RRF k=60`) | **94.4%** | **97.2%** | **0.9037** | 1.250 | 1.795 |

> **评测观察**：当低频/唯一故障码无法进入稠密词表或语义嵌入层被压缩时，`dense` 召回率跌至 `77.8%`；启用 `RRF (k=60)` 融合 `BM25` 稀疏检索后，系统在保持毫秒级检索延迟（P95 **1.795 ms**）的同时将 Recall@5 从 `77.8%` 拉升至 `97.2%`、MRR@5 从 `0.6759` 提升至 `0.9037`（生产环境配合 OpenAI/BGE 语义嵌入可进一步兼顾零词面重叠的同义词召回）。

---

## 🏗️ 架构局限性与生产演进路线

1. **BM25 持久化与大规模写放大**：当前单机版将语料全量保存在 `bm25_corpus.json`（已通过临时文件 + `os.replace` 原子写与 `_bm25_dirty` 惰性重建优化单机可靠性）。在十万级切片与高频删除场景下，应演进为 **Append-Only WAL 日志 + 墓碑占比 $>20\%$ 后台双缓冲 Compaction**，或迁移至原生支持标量过滤与混合检索的 **Elasticsearch / Milvus / Qdrant**。
2. **DB–向量跨引擎最终一致性**：当前采用 `try/except` 捕获 `db.commit()` 异常后调用 `delete_document_vectors` 补偿回滚；高并发生产环境建议升级为 **Transactional Outbox（事务发件箱）+ 状态机（`PENDING -> INDEXING -> READY/FAILED`）+ 异步 Worker 幂等重建**。

---

## 📡 API 接口

启动后访问 Swagger UI：**http://localhost:8000/docs**

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/v1/health` | GET | 健康检查（数据库 + 向量库状态） |
| `/api/v1/documents/upload` | POST | 上传文档（含 20MB 大小上限防 OOM 校验，自动解析→切分→双路索引） |
| `/api/v1/documents` | GET | 文档列表（分页） |
| `/api/v1/documents/{id}` | GET | 文档详情 |
| `/api/v1/documents/{id}` | DELETE | 删除文档（联动清理向量与 BM25 语料） |
| `/api/v1/documents/stats/overview` | GET | 知识库统计 |
| `/api/v1/chat` | POST | 多轮 RAG 问答（滑动窗口历史 + 问题改写 + RRF 混合检索） |
| `/api/v1/chat/stream` | POST | SSE 流式 RAG 问答（先输出 `sources` 溯源事件，再流式输出 `token` 与 `done`） |
| `/api/v1/chat/sessions` | GET | 会话列表 |
| `/api/v1/chat/sessions/{id}/messages` | GET | 会话消息历史 |
| `/api/v1/chat/sessions/{id}` | DELETE | 删除会话 |

### SSE 流式响应示例

```text
event: sources
data: {"session_id": 1, "sources": [{"document_name": "员工手册.pdf", "chunk_content": "...", "page": 4, "relevance_score": 0.95}], "rewritten_query": "年假需要提前几天申请？"}

event: token
data: {"content": "需要提前 "}

event: token
data: {"content": "3 个工作日提交审批。"}

event: done
data: {"session_id": 1, "message_id": 12, "answer": "需要提前 3 个工作日提交审批。", "sources": [...], "response_time": 0.85, "rewritten_query": "年假需要提前几天申请？"}
```

---

## 📄 License

MIT License
