from typing import List, Tuple, Optional
from dataclasses import dataclass
from langchain_core.documents import Document
from modules.vector_store import VectorStore
from config.config import TOP_K_RETRIEVAL, SIMILARITY_THRESHOLD


@dataclass
class RetrievalResult:
    content: str
    source: str
    score: float
    metadata: dict


class Retriever:
    def __init__(self, vector_store: VectorStore, top_k: int = TOP_K_RETRIEVAL, similarity_threshold: float = SIMILARITY_THRESHOLD):
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(self, query: str) -> List[RetrievalResult]:
        try:
            if self.vector_store.vectorstore is None:
                print("警告: 向量库未初始化")
                return []

            if self.vector_store.use_faiss:
                results = self._retrieve_faiss(query)
            else:
                results = self._retrieve_chroma(query)

            print(f"检索完成: 共找到 {len(results)} 条相关内容")
            return results
        except Exception as e:
            print(f"检索失败: {str(e)}")
            return []

    def _retrieve_faiss(self, query: str) -> List[RetrievalResult]:
        try:
            results_with_scores = self.vector_store.vectorstore.similarity_search_with_score(
                query,
                k=self.top_k,
            )
            retrieval_results = []
            for doc, score in results_with_scores:
                normalized_score = self._normalize_faiss_score(score)
                if normalized_score >= self.similarity_threshold:
                    retrieval_results.append(RetrievalResult(
                        content=doc.page_content,
                        source=doc.metadata.get("source", "unknown"),
                        score=normalized_score,
                        metadata=doc.metadata,
                    ))
            return retrieval_results
        except Exception as e:
            print(f"FAISS检索失败: {str(e)}")
            return []

    def _retrieve_chroma(self, query: str) -> List[RetrievalResult]:
        try:
            retriever = self.vector_store.as_retriever(
                top_k=self.top_k,
                score_threshold=self.similarity_threshold,
            )
            docs = retriever.get_relevant_documents(query)
            retrieval_results = []
            for doc in docs:
                retrieval_results.append(RetrievalResult(
                    content=doc.page_content,
                    source=doc.metadata.get("source", "unknown"),
                    score=doc.metadata.get("score", 0.0),
                    metadata=doc.metadata,
                ))
            return retrieval_results
        except Exception as e:
            print(f"Chroma检索失败: {str(e)}")
            return []

    def _normalize_faiss_score(self, score: float) -> float:
        import math
        similarity = 1.0 / (1.0 + math.exp(-score))
        return min(max(similarity, 0.0), 1.0)

    def get_context_string(self, query: str) -> str:
        results = self.retrieve(query)
        if not results:
            return ""
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"【参考资料{i}】\n来源: {result.source}\n内容: {result.content}")
        return "\n\n".join(context_parts)

    def get_context_documents(self, query: str) -> List[Document]:
        results = self.retrieve(query)
        return [Document(page_content=r.content, metadata=r.metadata) for r in results]

    def update_params(self, top_k: Optional[int] = None, similarity_threshold: Optional[float] = None):
        if top_k is not None:
            self.top_k = top_k
        if similarity_threshold is not None:
            self.similarity_threshold = similarity_threshold
        print(f"检索参数已更新: top_k={self.top_k}, similarity_threshold={self.similarity_threshold}")

    def get_retrieval_stats(self) -> dict:
        return {
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "vectorstore_initialized": self.vector_store.vectorstore is not None,
        }
