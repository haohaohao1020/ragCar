import json
import os
from typing import List, Optional, Generator
from datetime import datetime
from dataclasses import dataclass, asdict

from modules.doc_loader import DocumentLoader
from modules.text_splitter import TextSplitter
from modules.vector_store import VectorStore
from modules.retriever import Retriever, RetrievalResult
from modules.llm_engine import LLMEngine
from config.config import (
    UPLOADED_DOCS_PATH,
    VECTOR_DB_PATH,
    HISTORY_PATH,
    TOP_K_RETRIEVAL,
    SIMILARITY_THRESHOLD,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_TOP_P,
)


@dataclass
class ChatMessage:
    role: str
    content: str
    timestamp: str
    sources: Optional[List[dict]] = None


@dataclass
class RAGResponse:
    answer: str
    sources: List[RetrievalResult]
    context_used: bool


class RAGEngine:
    def __init__(self):
        self.doc_loader = DocumentLoader(UPLOADED_DOCS_PATH)
        self.text_splitter = TextSplitter(CHUNK_SIZE, CHUNK_OVERLAP)
        self.vector_store = VectorStore(VECTOR_DB_PATH, use_faiss=True)
        self.retriever = Retriever(self.vector_store, TOP_K_RETRIEVAL, SIMILARITY_THRESHOLD)
        self.llm_engine = LLMEngine()
        self.chat_history: List[ChatMessage] = []
        self.is_initialized = False

    def initialize(self) -> dict:
        print("正在初始化RAG引擎...")
        status = {
            "vector_store": False,
            "llm_model": False,
        }

        try:
            self.vector_store.load_vectorstore()
            if self.vector_store.vectorstore is not None:
                status["vector_store"] = True
                print("向量库加载成功")
        except Exception as e:
            print(f"向量库加载失败: {str(e)}")

        try:
            status["llm_model"] = self.llm_engine.initialize()
        except Exception as e:
            print(f"大模型加载失败: {str(e)}")

        self.load_chat_history()
        self.is_initialized = True
        print("RAG引擎初始化完成")
        return status

    def process_documents(self, file_paths: List[str]) -> dict:
        print(f"开始处理 {len(file_paths)} 个文档...")
        try:
            documents = self.doc_loader.load_multiple_files(file_paths)
            if not documents:
                return {"success": False, "message": "未加载到任何文档"}

            cleaned_documents = []
            for doc in documents:
                cleaned_content = self.doc_loader.clean_text(doc.page_content)
                doc.page_content = cleaned_content
                if cleaned_content.strip():
                    cleaned_documents.append(doc)

            if not cleaned_documents:
                return {"success": False, "message": "文档内容为空"}

            split_documents = self.text_splitter.split_documents(cleaned_documents)
            if not split_documents:
                return {"success": False, "message": "文档切片失败"}

            if self.vector_store.vectorstore is None:
                self.vector_store.create_vectorstore(split_documents)
            else:
                self.vector_store.add_documents(split_documents)

            stats = self.text_splitter.get_chunk_stats(split_documents)
            return {
                "success": True,
                "message": f"成功处理 {len(file_paths)} 个文档",
                "chunks_count": stats["total_chunks"],
                "stats": stats,
            }
        except Exception as e:
            return {"success": False, "message": f"文档处理失败: {str(e)}"}

    def query(self, question: str, use_rag: bool = True) -> RAGResponse:
        if not question.strip():
            return RAGResponse(
                answer="请输入有效的问题",
                sources=[],
                context_used=False,
            )

        sources = []
        context_str = ""

        if use_rag and self.vector_store.vectorstore is not None:
            sources = self.retriever.retrieve(question)
            if sources:
                context_str = self.retriever.get_context_string(question)

        if use_rag and not sources:
            return RAGResponse(
                answer="抱歉，知识库中暂未收录相关内容，无法为您解答。建议您尝试更精确的问题，或先导入相关文档到知识库。",
                sources=[],
                context_used=False,
            )

        chat_history_str = self._format_chat_history()
        answer = self.llm_engine.generate(question, context_str, chat_history_str)

        user_msg = ChatMessage(
            role="user",
            content=question,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        assistant_msg = ChatMessage(
            role="assistant",
            content=answer,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            sources=[{
                "content": s.content,
                "source": s.source,
                "score": s.score,
            } for s in sources],
        )

        self.chat_history.append(user_msg)
        self.chat_history.append(assistant_msg)
        self.save_chat_history()

        return RAGResponse(
            answer=answer,
            sources=sources,
            context_used=len(sources) > 0,
        )

    def query_stream(self, question: str, use_rag: bool = True) -> Generator[RAGResponse, None, None]:
        if not question.strip():
            yield RAGResponse(answer="请输入有效的问题", sources=[], context_used=False)
            return

        sources = []
        context_str = ""

        if use_rag and self.vector_store.vectorstore is not None:
            sources = self.retriever.retrieve(question)
            if sources:
                context_str = self.retriever.get_context_string(question)

        if use_rag and not sources:
            yield RAGResponse(
                answer="抱歉，知识库中暂未收录相关内容，无法为您解答。建议您尝试更精确的问题，或先导入相关文档到知识库。",
                sources=[],
                context_used=False,
            )
            return

        chat_history_str = self._format_chat_history()
        full_prompt = self.llm_engine._build_prompt(question, context_str, chat_history_str)

        for chunk in self.llm_engine.generate_stream(question, context_str, chat_history_str):
            yield RAGResponse(
                answer=chunk,
                sources=sources,
                context_used=len(sources) > 0,
            )

        user_msg = ChatMessage(
            role="user",
            content=question,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.chat_history.append(user_msg)

    def _format_chat_history(self, max_history: int = 6) -> str:
        recent_history = self.chat_history[-max_history:] if len(self.chat_history) > max_history else self.chat_history
        formatted = []
        for msg in recent_history:
            role_label = "用户" if msg.role == "user" else "助手"
            formatted.append(f"{role_label}: {msg.content}")
        return "\n".join(formatted)

    def clear_vectorstore(self) -> bool:
        return self.vector_store.delete_vectorstore()

    def clear_chat_history(self) -> bool:
        self.chat_history = []
        return self.save_chat_history()

    def save_chat_history(self) -> bool:
        try:
            os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
            history_data = [asdict(msg) for msg in self.chat_history]
            with open(HISTORY_PATH, "w", encoding="utf-8") as f:
                json.dump(history_data, f, ensure_ascii=False, indent=2)
            return True
        except Exception as e:
            print(f"保存历史记录失败: {str(e)}")
            return False

    def load_chat_history(self) -> bool:
        try:
            if os.path.exists(HISTORY_PATH):
                with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                    history_data = json.load(f)
                self.chat_history = [ChatMessage(**data) for data in history_data]
                print(f"加载了 {len(self.chat_history)} 条历史记录")
            return True
        except Exception as e:
            print(f"加载历史记录失败: {str(e)}")
            return False

    def get_chat_history(self) -> List[ChatMessage]:
        return self.chat_history

    def update_params(self, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None,
                       top_k: Optional[int] = None, similarity_threshold: Optional[float] = None,
                       temperature: Optional[float] = None, max_tokens: Optional[int] = None,
                       top_p: Optional[float] = None):
        if chunk_size is not None or chunk_overlap is not None:
            self.text_splitter.update_chunk_params(
                chunk_size or CHUNK_SIZE,
                chunk_overlap or CHUNK_OVERLAP,
            )
        if top_k is not None or similarity_threshold is not None:
            self.retriever.update_params(
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )
        if temperature is not None or max_tokens is not None or top_p is not None:
            self.llm_engine.llm.update_params(
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
            )

    def get_system_status(self) -> dict:
        return {
            "is_initialized": self.is_initialized,
            "vector_store": self.vector_store.get_vectorstore_stats(),
            "llm_engine": self.llm_engine.get_stats(),
            "retriever": self.retriever.get_retrieval_stats(),
            "chat_history_count": len(self.chat_history),
            "uploaded_files": self.doc_loader.list_uploaded_files(),
        }
