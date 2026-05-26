from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.config import CHUNK_SIZE, CHUNK_OVERLAP


class TextSplitter:
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        try:
            split_docs = self.splitter.split_documents(documents)
            split_docs = self._add_metadata(split_docs)
            print(f"文档切片完成: {len(documents)} 个文档 -> {len(split_docs)} 个文本块")
            return split_docs
        except Exception as e:
            print(f"文档切片失败: {str(e)}")
            return []

    def split_text(self, text: str) -> List[str]:
        try:
            chunks = self.splitter.split_text(text)
            return chunks
        except Exception as e:
            print(f"文本切片失败: {str(e)}")
            return []

    def _add_metadata(self, documents: List[Document]) -> List[Document]:
        for i, doc in enumerate(documents):
            if "chunk_id" not in doc.metadata:
                doc.metadata["chunk_id"] = i
            if "chunk_size" not in doc.metadata:
                doc.metadata["chunk_size"] = len(doc.page_content)
        return documents

    def get_chunk_stats(self, documents: List[Document]) -> dict:
        if not documents:
            return {"total_chunks": 0, "avg_size": 0, "max_size": 0, "min_size": 0}
        sizes = [len(doc.page_content) for doc in documents]
        return {
            "total_chunks": len(documents),
            "avg_size": sum(sizes) // len(sizes),
            "max_size": max(sizes),
            "min_size": min(sizes),
        }

    def update_chunk_params(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )
        print(f"已更新切片参数: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
