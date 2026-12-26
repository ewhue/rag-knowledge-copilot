"""
聊天服务 — RAG 检索问答（支持多轮记忆 + 上下文改写 + SSE 流式输出）

核心流程：
1. 接收用户问题与可选 session_id
2. 从 MySQL 读取同一会话最近 N 轮（默认 5 轮）滑动窗口历史记录
3. 若存在对话历史，先执行 Contextual Query Rewrite 将追问改写为独立检索问题
4. 调用向量检索服务获取最相关的文档块，并构建上下文与溯源列表
5. 将滑动窗口 chat_history 与检索上下文注入 Prompt，调用 LLM 生成回答（支持同步与流式）
6. 保存问答记录到 MySQL 并返回结果
"""

from dataclasses import dataclass
import time
from typing import Any, Iterator, Optional
from sqlalchemy.orm import Session

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from backend.config import get_settings
from backend.models import ChatSession, ChatMessage, Document
from backend.services.vector_service import VectorService
from backend.utils.logger import logger


# ============================================================
# 上下文问题改写提示词
# ============================================================
CONTEXTUALIZE_SYSTEM_PROMPT = """你是一个检索问题改写助手。
请结合【对话历史】与用户的【最新问题】，将最新问题改写为一个脱离历史对话也能独立理解的完整检索问题（Standalone Query）。

规则：
1. 如果最新问题包含代词指代（如“它”、“这个”、“上述规定”）或省略了关键主语，请结合历史补充完整。
2. 如果最新问题本身已经语义完整，或开启了全新话题，请保留其原意返回。
3. 只输出改写后的问题本身，不要回答问题，也不要添加任何解释或引号。"""


# ============================================================
# RAG 系统提示词
# ============================================================
RAG_SYSTEM_PROMPT = """你是"企业知识库 Copilot"，一个专业的企业内部知识问答助手。

你的任务：根据下方【参考文档】中检索到的内容，并结合多轮对话上下文，准确回答用户的问题。

规则：
1. **基于文档回答**：仅根据【参考文档】中的内容回答，不要凭空编造信息。
2. **诚实告知**：如果参考文档中没有足够信息来回答问题，请诚实地说："根据现有知识库内容，暂时无法回答此问题。建议上传相关文档后重试。"
3. **引用原文**：回答时尽量引用文档中的关键内容，增强可信度。
4. **格式清晰**：使用清晰、专业、易懂的中文回答，适当使用列表和分点格式。
5. **简洁有力**：回答要有条理，避免冗余重复。

【参考文档】
{context}"""


@dataclass
class PreparedRAGContext:
    """检索与上下文改写后的中间状态，供同步与流式问答复用"""
    session: ChatSession
    original_question: str
    rewritten_query: str
    chat_history: list[BaseMessage]
    context: str
    sources: list[dict]
    start_time: float


class ChatService:
    """RAG 检索问答服务"""

    def __init__(
        self,
        db: Session,
        llm: Optional[Any] = None,
        vector_service: Optional[Any] = None,
        history_window: Optional[int] = None,
    ):
        """
        初始化聊天服务。

        Args:
            db: 数据库会话（由 FastAPI 依赖注入提供）
            llm: 可选 LLM 实例（便于测试注入轻量桩对象）
            vector_service: 可选检索服务实例（默认使用全局单例）
            history_window: 可选多轮对话滑动窗口大小（默认读取配置）
        """
        self.db = db
        settings = get_settings()

        self.history_window = (
            settings.chat_history_window
            if history_window is None
            else max(0, int(history_window))
        )

        if llm is not None:
            self.llm = llm
        else:
            self.llm = ChatOpenAI(
                model=settings.llm_model_name,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                temperature=0.7,
                max_tokens=2000,
            )
            logger.info(
                "LLM 已初始化: model='{}', base_url='{}'",
                settings.llm_model_name, settings.openai_base_url,
            )

        self.vector_service = (
            vector_service
            if vector_service is not None
            else VectorService.get_instance()
        )

    # ----------------------------------------------------------
    # 核心问答方法（同步）
    # ----------------------------------------------------------
    def ask(
        self,
        question: str,
        session_id: Optional[int] = None,
        top_k: int = 4,
        history_window: Optional[int] = None,
    ) -> dict:
        """
        RAG 问答：加载历史 → 改写问题 → 检索 → 注入历史并生成回答 → 保存记录。

        Args:
            question: 用户问题
            session_id: 会话 ID（为空则自动创建新会话）
            top_k: 检索返回的最相关文档块数量
            history_window: 本次请求的滑动窗口大小（为空则使用实例默认配置）

        Returns:
            {
                "answer": str,
                "sources": list,
                "session_id": int,
                "message_id": int,
                "rewritten_query": str,
            }
        """
        prepared = self.prepare_rag_context(
            question=question,
            session_id=session_id,
            top_k=top_k,
            history_window=history_window,
        )

        answer = self._generate_answer(
            question=prepared.original_question,
            context=prepared.context,
            chat_history=prepared.chat_history,
        )

        response_time = round(time.time() - prepared.start_time, 2)
        logger.info("回答生成完成，耗时 {}s", response_time)

        message = self._save_message(
            session=prepared.session,
            question=prepared.original_question,
            answer=answer,
            sources=prepared.sources,
            response_time=response_time,
        )

        return {
            "answer": answer,
            "sources": prepared.sources,
            "session_id": prepared.session.id,
            "message_id": message.id,
            "rewritten_query": prepared.rewritten_query,
        }

    # ----------------------------------------------------------
    # 核心问答方法（SSE 流式）
    # ----------------------------------------------------------
    def prepare_rag_context(
        self,
        question: str,
        session_id: Optional[int] = None,
        top_k: int = 4,
        history_window: Optional[int] = None,
    ) -> PreparedRAGContext:
        """准备多轮历史、改写检索词并执行文档检索"""
        start_time = time.time()
        logger.info("收到问题: '{}'", question[:80])

        session = self._get_or_create_session(session_id, question)
        recent_messages = self.get_recent_history(
            session_id=session.id,
            max_turns=history_window,
        )
        chat_history = self.format_chat_history(recent_messages)

        standalone_query = self._rewrite_query(question, chat_history)
        if standalone_query != question:
            logger.info(
                "问题上下文改写: '{}' -> '{}'",
                question[:60], standalone_query[:60],
            )

        valid_doc_ids = self._get_valid_document_ids()
        search_results = self.vector_service.search(
            query=standalone_query,
            top_k=top_k,
            valid_document_ids=valid_doc_ids,
        )
        logger.info("检索到 {} 条相关文档块", len(search_results))

        context, sources = self._build_context(search_results)
        return PreparedRAGContext(
            session=session,
            original_question=question,
            rewritten_query=standalone_query,
            chat_history=chat_history,
            context=context,
            sources=sources,
            start_time=start_time,
        )

    def stream_from_prepared(
        self,
        prepared: PreparedRAGContext,
    ) -> Iterator[dict]:
        """
        基于已检索的上下文流式生成 SSE 事件：
        1. event: sources — 优先下发引用来源片段与改写后问题
        2. event: token   — 逐块下发模型生成文本
        3. event: done    — 持久化消息并返回最终元信息
        """
        yield {
            "event": "sources",
            "data": {
                "session_id": prepared.session.id,
                "sources": prepared.sources,
                "rewritten_query": prepared.rewritten_query,
            },
        }

        answer_chunks: list[str] = []
        try:
            for chunk in self._stream_answer(
                question=prepared.original_question,
                context=prepared.context,
                chat_history=prepared.chat_history,
            ):
                if chunk:
                    answer_chunks.append(chunk)
                    yield {
                        "event": "token",
                        "data": {"content": chunk},
                    }
        except Exception as e:
            logger.error("流式 LLM 调用失败: {}", str(e))
            error_text = f"抱歉，AI 回答生成失败：{str(e)}。请检查 API Key 配置是否正确。"
            if not answer_chunks:
                answer_chunks.append(error_text)
                yield {
                    "event": "token",
                    "data": {"content": error_text},
                }
            yield {
                "event": "error",
                "data": {"message": str(e)},
            }

        full_answer = "".join(answer_chunks)
        response_time = round(time.time() - prepared.start_time, 2)
        message = self._save_message(
            session=prepared.session,
            question=prepared.original_question,
            answer=full_answer,
            sources=prepared.sources,
            response_time=response_time,
        )

        yield {
            "event": "done",
            "data": {
                "session_id": prepared.session.id,
                "message_id": message.id,
                "answer": full_answer,
                "sources": prepared.sources,
                "response_time": response_time,
                "rewritten_query": prepared.rewritten_query,
            },
        }

    def stream_ask(
        self,
        question: str,
        session_id: Optional[int] = None,
        top_k: int = 4,
        history_window: Optional[int] = None,
    ) -> Iterator[dict]:
        """一步执行检索与流式问答生成器"""
        prepared = self.prepare_rag_context(
            question=question,
            session_id=session_id,
            top_k=top_k,
            history_window=history_window,
        )
        yield from self.stream_from_prepared(prepared)

    # ----------------------------------------------------------
    # 滑动窗口历史读取与格式化
    # ----------------------------------------------------------
    def get_recent_history(
        self,
        session_id: int,
        max_turns: Optional[int] = None,
    ) -> list[ChatMessage]:
        """
        从数据库读取指定会话最近 max_turns 轮对话记录，并按时间正序返回。
        """
        limit = self.history_window if max_turns is None else max(0, int(max_turns))
        if limit == 0:
            return []

        rows = (
            self.db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
            .limit(limit)
            .all()
        )
        return list(reversed(rows))

    @staticmethod
    def format_chat_history(
        messages: list[Any],
        max_answer_chars: int = 1000,
    ) -> list[BaseMessage]:
        """
        将历史 ChatMessage 列表转换为 LangChain 多轮消息序列 [HumanMessage, AIMessage, ...]。
        """
        formatted: list[BaseMessage] = []
        for msg in messages:
            question = (getattr(msg, "question", "") or "").strip()
            answer = (getattr(msg, "answer", "") or "").strip()
            if question:
                formatted.append(HumanMessage(content=question))
            if answer:
                if max_answer_chars > 0 and len(answer) > max_answer_chars:
                    answer = answer[:max_answer_chars] + "..."
                formatted.append(AIMessage(content=answer))
        return formatted

    @staticmethod
    def format_history_text(
        messages: list[Any],
        max_answer_chars: int = 400,
    ) -> str:
        """将历史记录格式化为可读文本（便于提示词预览或调试）。"""
        lines: list[str] = []
        for msg in messages:
            question = (getattr(msg, "question", "") or "").strip()
            answer = (getattr(msg, "answer", "") or "").strip()
            if max_answer_chars > 0 and len(answer) > max_answer_chars:
                answer = answer[:max_answer_chars] + "..."
            if question:
                lines.append(f"用户: {question}")
            if answer:
                lines.append(f"助手: {answer}")
        return "\n".join(lines)

    # ----------------------------------------------------------
    # 内部方法
    # ----------------------------------------------------------
    def _rewrite_query(
        self,
        question: str,
        chat_history: list[BaseMessage],
    ) -> str:
        """
        结合历史上下文将追问改写为独立检索问题。
        若无历史记录或改写失败，优雅降级返回原始问题。
        """
        if not chat_history:
            return question

        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "最新问题：{question}"),
        ])

        try:
            rewritten = self._invoke_prompt(
                rewrite_prompt,
                {
                    "chat_history": chat_history,
                    "question": question,
                },
            )
            cleaned = (rewritten or "").strip().strip('"').strip("'")
            return cleaned if cleaned else question
        except Exception as e:
            logger.warning("上下文问题改写失败，回退使用原问题: {}", str(e))
            return question

    def _get_or_create_session(
        self,
        session_id: Optional[int],
        question: str,
    ) -> ChatSession:
        """获取已有会话或创建新会话"""
        if session_id:
            session = self.db.query(ChatSession).filter(
                ChatSession.id == session_id,
                ChatSession.is_active == True,
            ).first()
            if not session:
                raise ValueError(f"会话 {session_id} 不存在或已关闭")
            return session

        title = question[:50] + ("..." if len(question) > 50 else "")
        session = ChatSession(title=title)
        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)
        logger.info("创建新会话: id={}, title='{}'", session.id, session.title)
        return session

    def _get_valid_document_ids(self) -> set[int]:
        """获取所有已完成处理的文档 ID，用于过滤陈旧向量"""
        docs = self.db.query(Document.id).filter(
            Document.status == "completed"
        ).all()
        return {doc.id for doc in docs}

    def _build_context(
        self,
        search_results: list[dict],
    ) -> tuple[str, list[dict]]:
        """将检索结果构建为 LLM 上下文和引用来源列表。"""
        if not search_results:
            return "未找到相关文档内容。", []

        context_parts = []
        sources = []

        for i, result in enumerate(search_results, 1):
            page_info = (
                f"(第{result['page_number']}页)"
                if result.get("page_number") is not None
                else ""
            )
            context_parts.append(
                f"[文档{i}] 来源: {result['document_name']}{page_info}\n"
                f"{result['content']}"
            )

            sources.append({
                "document_name": result["document_name"],
                "chunk_content": result["content"][:300],
                "page": result.get("page_number"),
                "relevance_score": result["relevance_score"],
            })

        context = "\n\n---\n\n".join(context_parts)
        return context, sources

    def _build_qa_prompt(self) -> ChatPromptTemplate:
        """构建注入滑动窗口历史的 RAG Prompt"""
        return ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])

    def _invoke_prompt(
        self,
        prompt: ChatPromptTemplate,
        variables: dict[str, Any],
    ) -> str:
        """统一执行 Prompt + LLM（兼容 LangChain Runnable 与轻量桩对象）"""
        if isinstance(self.llm, Runnable):
            chain = prompt | self.llm | StrOutputParser()
            return chain.invoke(variables)

        prompt_value = prompt.invoke(variables)
        response = self.llm.invoke(prompt_value)
        return response.content if hasattr(response, "content") else str(response)

    def _stream_prompt(
        self,
        prompt: ChatPromptTemplate,
        variables: dict[str, Any],
    ) -> Iterator[str]:
        """统一流式执行 Prompt + LLM（兼容 LangChain Runnable 与轻量桩对象）"""
        if isinstance(self.llm, Runnable):
            chain = prompt | self.llm | StrOutputParser()
            yield from chain.stream(variables)
            return

        prompt_value = prompt.invoke(variables)
        if hasattr(self.llm, "stream"):
            for chunk in self.llm.stream(prompt_value):
                yield chunk.content if hasattr(chunk, "content") else str(chunk)
        else:
            response = self.llm.invoke(prompt_value)
            yield response.content if hasattr(response, "content") else str(response)

    def _generate_answer(
        self,
        question: str,
        context: str,
        chat_history: Optional[list[BaseMessage]] = None,
    ) -> str:
        """调用 LLM 生成完整回答"""
        prompt = self._build_qa_prompt()
        variables = {
            "context": context,
            "chat_history": chat_history or [],
            "question": question,
        }
        try:
            return self._invoke_prompt(prompt, variables)
        except Exception as e:
            logger.error("LLM 调用失败: {}", str(e))
            return f"抱歉，AI 回答生成失败：{str(e)}。请检查 API Key 配置是否正确。"

    def _stream_answer(
        self,
        question: str,
        context: str,
        chat_history: Optional[list[BaseMessage]] = None,
    ) -> Iterator[str]:
        """流式调用 LLM 生成回答片段"""
        prompt = self._build_qa_prompt()
        variables = {
            "context": context,
            "chat_history": chat_history or [],
            "question": question,
        }
        yield from self._stream_prompt(prompt, variables)

    def _save_message(
        self,
        session: ChatSession,
        question: str,
        answer: str,
        sources: list[dict],
        response_time: float,
    ) -> ChatMessage:
        """保存聊天消息到数据库"""
        message = ChatMessage(
            session_id=session.id,
            question=question,
            answer=answer,
            source_chunks=sources,
            response_time=response_time,
        )
        self.db.add(message)

        session.message_count += 1

        self.db.commit()
        self.db.refresh(message)

        logger.info(
            "消息已保存: session_id={}, message_id={}, response_time={}s",
            session.id, message.id, response_time,
        )
        return message
