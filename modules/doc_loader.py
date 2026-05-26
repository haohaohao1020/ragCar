import os
import re
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredMarkdownLoader,
    PyPDFLoader,
)
from langchain_core.documents import Document


@dataclass
class DocumentInfo:
    file_path: str
    file_name: str
    file_type: str
    content: str
    char_count: int


class DocumentLoader:
    def __init__(self, upload_dir: str):
        self.upload_dir = upload_dir
        os.makedirs(upload_dir, exist_ok=True)

    def load_file(self, file_path: str) -> List[Document]:
        ext = Path(file_path).suffix.lower()
        try:
            if ext == ".txt":
                loader = TextLoader(file_path, encoding="utf-8")
                return loader.load()
            elif ext == ".md":
                loader = UnstructuredMarkdownLoader(file_path, mode="elements")
                return loader.load()
            elif ext == ".pdf":
                loader = PyPDFLoader(file_path)
                return loader.load()
            else:
                raise ValueError(f"不支持的文件格式: {ext}")
        except Exception as e:
            raise Exception(f"文件加载失败: {file_path}, 错误: {str(e)}")

    def load_multiple_files(self, file_paths: List[str]) -> List[Document]:
        all_documents = []
        for file_path in file_paths:
            try:
                docs = self.load_file(file_path)
                all_documents.extend(docs)
            except Exception as e:
                print(f"警告: 加载文件 {file_path} 失败: {str(e)}")
                continue
        return all_documents

    def load_directory(self, directory: str) -> List[Document]:
        file_paths = []
        for ext in [".txt", ".md", ".pdf"]:
            file_paths.extend(Path(directory).glob(f"*{ext}"))
        file_paths = [str(p) for p in file_paths]
        return self.load_multiple_files(file_paths)

    def clean_text(self, text: str) -> str:
        text = text.replace("\u3000", " ")
        keep_chars = '\u4e00-\u9fa5a-zA-Z0-9\uff0c\u3002\uff01\uff1f\u3001\uff1b\uff1a\u201c\u201d\u2018\u2019\uff08\uff09\u300a\u300b'
        text = re.sub(r'[^' + keep_chars + r'\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text

    def get_document_info(self, file_path: str) -> Optional[DocumentInfo]:
        try:
            docs = self.load_file(file_path)
            if docs:
                content = "\n".join([doc.page_content for doc in docs])
                content = self.clean_text(content)
                return DocumentInfo(
                    file_path=file_path,
                    file_name=Path(file_path).name,
                    file_type=Path(file_path).suffix.lower(),
                    content=content,
                    char_count=len(content),
                )
            return None
        except Exception as e:
            print(f"获取文档信息失败: {str(e)}")
            return None

    def list_uploaded_files(self) -> List[dict]:
        files = []
        if os.path.exists(self.upload_dir):
            for f in os.listdir(self.upload_dir):
                f_path = os.path.join(self.upload_dir, f)
                if os.path.isfile(f_path):
                    files.append({
                        "file_name": f,
                        "file_path": f_path,
                        "upload_time": os.path.getmtime(f_path),
                    })
        return files

    def delete_file(self, file_path: str) -> bool:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                return True
            return False
        except Exception as e:
            print(f"删除文件失败: {str(e)}")
            return False

    def delete_all_files(self) -> bool:
        try:
            for f in os.listdir(self.upload_dir):
                f_path = os.path.join(self.upload_dir, f)
                if os.path.isfile(f_path):
                    os.remove(f_path)
            return True
        except Exception as e:
            print(f"清空文件失败: {str(e)}")
            return False
