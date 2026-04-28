# 🤖 RAG Knowledge Copilot

**基于 RAG（Retrieval-Augmented Generation）的企业知识库问答系统**

> Upload docs → Auto parse, chunk & vectorize → Ask questions → Get cited answers  
> 上传文档 → 自动解析切分向量化 → 输入问题获取精准回答 → 回答附带引用来源

---

## ✨ 功能特性

| 功能 | 说明 |
|------|------|
| 📤 **文档上传** | 支持 PDF、TXT、Markdown 格式，上传后自动处理 |
| 🔄 **自动处理** | 文档解析 → 文本切分 → Embedding 向量化 → FAISS 入库，全流程自动化 |
| 🔍 **智能检索** | 基于 FAISS 向量相似度检索，快速找到最相关的文档片段 |
| 💡 **精准回答** | 大模型结合检索结果生成回答，所有回答均可溯源 |
| 📎 **引用来源** | 回答中附带引用的原文片段、来源文档名、页码、相关度分数 |
| 💬 **多轮对话** | 支持多个独立会话，可切换、删除历史会话 |
| 📋 **文档管理** | 查看已上传文档列表、处理状态、一键删除 |
| 🐳 **一键部署** | Docker Compose 一键启动全部服务 |

---

## 🛠️ 技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| 前端 | **Streamlit** | 聊天界面、文档管理界面 |
| 后端 | **FastAPI** | REST API 服务 |
| AI 框架 | **LangChain** | 文档加载、文本切分、RAG Chain |
| 大模型 | **OpenAI GPT** | 聊天回答生成（可替换其他模型） |
| 向量化 | **OpenAI Embeddings** | 文本转向量（可替换本地模型） |
| 向量库 | **FAISS** | 向量存储与相似度检索 |
| 数据库 | **MySQL 8.0** | 文档元数据、聊天记录持久化 |
| 部署 | **Docker + Compose** | 容器化一键部署 |
| Python | **3.11** | 运行环境 |

---

## 📁 项目结构

```
rag-knowledge-copilot/
│
├── backend/                        # FastAPI 后端
│   ├── __init__.py
│   ├── main.py                     # 🚀 入口: 注册路由、CORS、生命周期
│   ├── config.py                   # ⚙️ 配置管理: pydantic-settings 读取 .env
│   ├── database.py                 # 🗄️ 数据库: SQLAlchemy 连接池、重试、依赖注入
│   ├── models.py                   # 📊 ORM: documents / chunks / sessions / messages
│   ├── schemas.py                  # 📐 Pydantic: 请求校验 & 响应序列化
│   │
│   ├── routers/                    # 🌐 API 路由
│   │   ├── documents.py            #   上传 / 列表 / 详情 / 删除 / 统计
│   │   └── chat.py                 #   RAG问答 / 会话列表 / 消息历史 / 删除会话
│   │
│   ├── services/                   # 🧠 业务逻辑层
│   │   ├── document_service.py     #   文档 CRUD + 处理流水线(解析→切分→向量化)
│   │   ├── vector_service.py       #   FAISS 向量库管理(单例、线程安全)
│   │   └── chat_service.py         #   RAG 问答(检索→Prompt→LLM→保存)
│   │
│   └── utils/                      # 🔧 工具
│       ├── file_parser.py          #   PDF/TXT/MD 文件解析器
│       └── logger.py               #   loguru 日志(控制台彩色+文件轮转)
│
├── frontend/                       # Streamlit 前端
│   ├── app.py                      # 🏠 首页: 状态面板、统计、导航
│   ├── utils.py                    # 🔗 API 调用封装
│   └── pages/
│       ├── 1_💬_Chat.py            # 💬 聊天: 会话管理、引用来源展示
│       └── 2_📄_Documents.py       # 📄 文档: 上传、列表、删除
│
├── scripts/
│   └── init_db.sql                 # 建库建表 SQL (4 张表)
│
├── data/                           # 运行时数据 (Docker volume 挂载)
│   ├── uploads/                    #   上传的原始文档
│   └── vector_store/               #   FAISS 索引文件
│
├── .env.example                    # 环境变量模板
├── .gitignore
├── .dockerignore
├── requirements.txt                # Python 依赖
├── Dockerfile
├── docker-compose.yml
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
| `LOG_LEVEL` | 日志级别 | `INFO` | |

---

## 🚀 快速启动

### 方式一：Docker 部署（推荐 ⭐）

> 前提条件：已安装 [Docker](https://www.docker.com/) 和 Docker Compose

```bash
# 1. 克隆项目
git clone https://github.com/ewhue/rag-knowledge-copilot.git
cd rag-knowledge-copilot

# 2. 配置环境变量
copy .env.example .env
# 📝 编辑 .env，填入你的 OPENAI_API_KEY

# 3. 一键启动（首次会构建镜像，约 3-5 分钟）
docker-compose up --build

# 4. 看到以下日志说明启动成功：
#    kb-copilot-backend  | ✅ 后端启动完成
#    kb-copilot-frontend | You can now view your Streamlit app

# 5. 打开浏览器
#    🖥️ 前端界面:  http://localhost:8501
#    📖 API 文档:  http://localhost:8000/docs
```

**常用 Docker 命令：**

```bash
# 后台运行
docker-compose up -d --build

# 查看日志
docker-compose logs -f backend
docker-compose logs -f frontend

# 停止服务
docker-compose down

# 停止并清除所有数据（包括数据库）
docker-compose down -v

# 仅重启后端
docker-compose restart backend
```

---

### 方式二：本地开发

> 前提条件：Python 3.11、MySQL 8.0 已安装并运行

#### 第 1 步：创建虚拟环境

```bash
cd rag-knowledge-copilot

# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

#### 第 2 步：安装依赖

```bash
pip install -r requirements.txt
```

#### 第 3 步：配置环境变量

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # Mac/Linux
```

编辑 `.env` 文件，**必须修改**以下两项：

```ini
OPENAI_API_KEY=sk-你的真实密钥
MYSQL_HOST=localhost       # ← 本地开发改为 localhost
```

#### 第 4 步：初始化数据库

```bash
mysql -u root -p < scripts/init_db.sql
```

或者手动登录 MySQL 执行：

```sql
source scripts/init_db.sql;
```

#### 第 5 步：启动后端（终端 1）

```bash
python -m backend.main
```

看到如下输出说明成功：

```
✅ 数据库初始化完成
✅ 后端启动完成，监听 0.0.0.0:8000
📖 API 文档: http://localhost:8000/docs
```

#### 第 6 步：启动前端（终端 2）

```bash
cd frontend
streamlit run app.py
```

看到如下输出说明成功：

```
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```

#### 第 7 步：开始使用

1. 打开 http://localhost:8501
2. 进入 **📄 文档管理**，上传一个文档
3. 进入 **💬 智能问答**，输入与文档相关的问题
4. 查看 AI 回答和引用来源

---

## 📡 API 接口

启动后访问 Swagger UI：**http://localhost:8000/docs**

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/v1/health` | GET | 健康检查（数据库 + 向量库状态） |
| `/api/v1/documents/upload` | POST | 上传文档（自动解析→切分→向量化） |
| `/api/v1/documents` | GET | 文档列表（分页） |
| `/api/v1/documents/{id}` | GET | 文档详情 |
| `/api/v1/documents/{id}` | DELETE | 删除文档 |
| `/api/v1/documents/stats/overview` | GET | 知识库统计 |
| `/api/v1/chat` | POST | RAG 问答（检索 + 生成 + 引用） |
| `/api/v1/chat/sessions` | GET | 会话列表 |
| `/api/v1/chat/sessions/{id}/messages` | GET | 会话消息历史 |
| `/api/v1/chat/sessions/{id}` | DELETE | 删除会话 |

---

## 🗄️ 数据库设计

共 4 张表：

```
documents ──────── document_chunks      (一个文档 → 多个文本块)
chat_sessions ──── chat_messages        (一个会话 → 多条消息)
```

| 表名 | 说明 | 核心字段 |
|------|------|---------|
| `documents` | 文档元数据 | filename, file_type, file_size, status, chunk_count |
| `document_chunks` | 文档文本块 | document_id, chunk_index, content, page_number, vector_id |
| `chat_sessions` | 聊天会话 | title, is_active, message_count |
| `chat_messages` | 聊天消息 | session_id, question, answer, source_chunks, response_time |

---

## ❓ 常见问题 & 排查

### 1. 后端启动报错 `数据库连接失败`

```
sqlalchemy.exc.OperationalError: Can't connect to MySQL server
```

**排查步骤：**
- 确认 MySQL 已启动：`mysql -u root -p -e "SELECT 1;"`
- 检查 `.env` 中 `MYSQL_HOST` 是否正确:
  - 本地开发：`MYSQL_HOST=localhost`
  - Docker 中：`MYSQL_HOST=mysql`
- 检查 MySQL 端口和密码是否匹配
- Docker 环境下：等待 MySQL 健康检查通过后再启动后端（compose 已自动处理）

---

### 2. 上传文档后报错 `OpenAI API error`

```
openai.AuthenticationError: Incorrect API key provided
```

**排查步骤：**
- 检查 `.env` 中 `OPENAI_API_KEY` 是否正确填写
- 确认 API Key 有效且有余额
- 如果使用代理，检查 `OPENAI_BASE_URL` 是否设置正确
- 在中国大陆需要代理或使用第三方转发地址

---

### 3. `ModuleNotFoundError: No module named 'xxx'`

**排查步骤：**
- 确认已激活虚拟环境：`venv\Scripts\activate`
- 重新安装依赖：`pip install -r requirements.txt`
- 检查 Python 版本：`python --version`（需要 3.11）

---

### 4. Streamlit 页面显示 `后端服务未连接`

**排查步骤：**
- 确认后端已在 8000 端口运行
- 本地开发确认 `.env` 中没有设置 `BACKEND_URL`（默认 `http://localhost:8000`）
- Docker 中前端通过 `http://backend:8000` 访问后端（compose 已自动配置）

---

### 5. Docker 构建报错 `pip install failed`

**排查步骤：**
- 检查网络连接，pip 使用了清华镜像源加速
- 如果仍然慢，可以在 `Dockerfile` 中更换镜像源：
  ```
  -i https://mirrors.aliyun.com/pypi/simple
  ```
- 重试：`docker-compose build --no-cache`

---

### 6. 端口被占用 `Address already in use`

```bash
# 查看占用端口的进程
netstat -ano | findstr :8000    # Windows
lsof -i :8000                  # Mac/Linux

# 修改端口：编辑 .env
BACKEND_PORT=8001              # 后端改为 8001
```

---

### 7. PDF 解析出乱码

**排查步骤：**
- 确认 PDF 不是扫描件（扫描件需要 OCR，当前不支持）
- 尝试用其他 PDF 阅读器打开确认文字可选中复制
- 如果是中文编码问题，检查 PDF 是否使用标准字体

---

### 8. 回答质量不好 / 未引用正确文档

**优化建议：**
- 调整 `.env` 中的 `CHUNK_SIZE`（建议 300~800）
- 增大 `RETRIEVER_TOP_K`（从 4 提高到 6-8）
- 使用更强的模型：将 `LLM_MODEL_NAME` 改为 `gpt-4` 或 `gpt-4o`
- 确保上传的文档内容与问题相关

---

## 🔮 后续扩展方向

- [ ] 接入 LangGraph 实现 Agent 工作流
- [ ] 支持更多文档格式（Word、Excel、HTML）
- [ ] 接入国产模型（通义千问、DeepSeek、GLM）
- [ ] 添加用户认证（JWT）
- [ ] 流式回答（SSE / WebSocket）
- [ ] 文档 OCR 支持（扫描件识别）
- [ ] 管理后台（用户管理、使用统计）

---

## 📄 License

MIT License

---

> 🎓 本项目涵盖前后端开发、AI 应用（RAG / LangChain）、数据库设计、Docker 部署等技术栈，结构清晰、代码规范、注释完善。

⭐ **If you find this project helpful, please give it a star!**
