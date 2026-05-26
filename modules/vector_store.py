import os
import shutil
from typing import List, Optional
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores import Chroma
from config.config import (
    VECTOR_DB_PATH,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_MODEL_PATH,
    EMBEDDING_MODEL_NAME,
)


class VectorStore:
    def __init__(self, persist_directory: str = VECTOR_DB_PATH, use_faiss: bool = True):
        self.persist_directory = persist_directory
        self.use_faiss = use_faiss
        self.embeddings = self._load_embeddings()
        self.vectorstore = None
        os.makedirs(persist_directory, exist_ok=True)

    def _load_embeddings(self):
        print(f"正在加载嵌入模型: {EMBEDDING_MODEL_NAME}")
        try:
            if os.path.exists(EMBEDDING_MODEL_PATH):
                embeddings = HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL_PATH,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
                print(f"从本地加载嵌入模型成功: {EMBEDDING_MODEL_PATH}")
            else:
                embeddings = HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL_NAME,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
                print(f"从HuggingFace加载嵌入模型成功: {EMBEDDING_MODEL_NAME}")
            return embeddings
        except Exception as e:
            print(f"加载嵌入模型失败: {str(e)}")
            raise

    def create_vectorstore(self, documents: List[Document]):
        try:
            if self.use_faiss:
                print("正在创建FAISS向量库...")
                self.vectorstore = FAISS.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                )
                self._save_faiss()
                print(f"FAISS向量库创建成功，共 {len(documents)} 个文本块")
            else:
                print("正在创建Chroma向量库...")
                self.vectorstore = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=self.persist_directory,
                )
                self.vectorstore.persist()
                print(f"Chroma向量库创建成功，共 {len(documents)} 个文本块")
            return self.vectorstore
        except Exception as e:
            print(f"创建向量库失败: {str(e)}")
            raise

    def _save_faiss(self):
        try:
            faiss_path = os.path.join(self.persist_directory, "faiss_index")
            os.makedirs(faiss_path, exist_ok=True)
            self.vectorstore.save_local(faiss_path)
            print(f"FAISS向量库已保存到: {faiss_path}")
        except Exception as e:
            print(f"保存FAISS向量库失败: {str(e)}")

    def load_vectorstore(self):
        try:
            if self.use_faiss:
                faiss_path = os.path.join(self.persist_directory, "faiss_index")
                if os.path.exists(faiss_path):
                    print(f"正在从本地加载FAISS向量库: {faiss_path}")
                    self.vectorstore = FAISS.load_local(
                        faiss_path,
                        self.embeddings,
                        allow_dangerous_deserialization=True,
                    )
                    print("FAISS向量库加载成功")
                    return self.vectorstore
            else:
                if os.path.exists(os.path.join(self.persist_directory, "chroma.sqlite3")):
                    print(f"正在从本地加载Chroma向量库: {self.persist_directory}")
                    self.vectorstore = Chroma(
                        persist_directory=self.persist_directory,
                        embedding_function=self.embeddings,
                    )
                    print("Chroma向量库加载成功")
                    return self.vectorstore
            print("未找到已有的向量库")
            return None
        except Exception as e:
            print(f"加载向量库失败: {str(e)}")
            return None

    def add_documents(self, documents: List[Document]):
        try:
            if self.vectorstore is None:
                self.create_vectorstore(documents)
            else:
                self.vectorstore.add_documents(documents)
                if self.use_faiss:
                    self._save_faiss()
                else:
                    self.vectorstore.persist()
                print(f"已添加 {len(documents)} 个新文档块到向量库")
        except Exception as e:
            print(f"添加文档到向量库失败: {str(e)}")

    def delete_vectorstore(self):
        try:
            if os.path.exists(self.persist_directory):
                shutil.rmtree(self.persist_directory)
                os.makedirs(self.persist_directory, exist_ok=True)
                self.vectorstore = None
                print("向量库已清空")
            return True
        except Exception as e:
            print(f"清空向量库失败: {str(e)}")
            return False

    def get_vectorstore_stats(self) -> dict:
        if self.vectorstore is None:
            return {"total_chunks": 0, "status": "未初始化"}
        try:
            if self.use_faiss:
                return {
                    "total_chunks": self.vectorstore.index.ntotal,
                    "status": "正常",
                    "type": "FAISS",
                }
            else:
                return {
                    "total_chunks": len(self.vectorstore.get()["ids"]),
                    "status": "正常",
                    "type": "Chroma",
                }
        except Exception as e:
            return {"error": str(e), "status": "异常"}

    def as_retriever(self, top_k: int = 4, score_threshold: float = 0.3):
        if self.vectorstore is None:
            raise ValueError("向量库未初始化，请先创建或加载向量库")
        search_kwargs = {"k": top_k}
        if not self.use_faiss:
            search_kwargs["score_threshold"] = score_threshold
        return self.vectorstore.as_retriever(search_kwargs=search_kwargs)
