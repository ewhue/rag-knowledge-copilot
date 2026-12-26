"""
配置管理模块

使用 pydantic-settings 从 .env 文件读取所有配置项。
其他模块通过 get_settings() 获取配置单例，避免重复读取。
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用全局配置，所有值从 .env 文件读取"""

    # ---------- OpenAI 配置 ----------
    openai_api_key: str = "sk-your-key"
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model_name: str = "gpt-3.5-turbo"
    embedding_model_name: str = "text-embedding-ada-002"

    # ---------- MySQL 配置 ----------
    mysql_host: str = "mysql"           # Docker默认，本地开发改为 localhost
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = "kb_copilot_2026"
    mysql_database: str = "kb_copilot"

    # ---------- FastAPI 配置 ----------
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    log_level: str = "INFO"

    # ---------- 文档处理配置 ----------
    chunk_size: int = 500
    chunk_overlap: int = 50
    retriever_top_k: int = 4
    hybrid_rrf_k: int = 60              # BM25 + FAISS RRF 融合平滑常数 k

    # ---------- 对话与安全配置 ----------
    chat_history_window: int = 5        # 多轮对话滑动窗口（最近 N 轮）
    max_upload_size_mb: int = 20        # 上传文件大小上限（MB），防 OOM

    # ---------- 文件存储路径 ----------
    upload_dir: str = "./data/uploads"
    vector_store_dir: str = "./data/vector_store"

    @property
    def mysql_url(self) -> str:
        """构建 MySQL 连接字符串（SQLAlchemy 格式）"""
        return (
            f"mysql+pymysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}"
            f"?charset=utf8mb4"
        )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,      # 环境变量名不区分大小写
        extra="ignore",            # 忽略 .env 中多余的变量
    )


@lru_cache()
def get_settings() -> Settings:
    """
    获取配置单例。

    使用 lru_cache 保证整个应用生命周期内只读取一次 .env 文件。
    如果需要刷新配置，调用 get_settings.cache_clear()。
    """
    return Settings()
