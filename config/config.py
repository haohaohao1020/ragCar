import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

EMBEDDING_MODEL_PATH = os.path.join(BASE_DIR, "models", "bge-small-zh-v1.5")
LLM_MODEL_PATH = os.path.join(BASE_DIR, "models", "qwen2-7b-instruct")
VECTOR_DB_PATH = os.path.join(BASE_DIR, "data", "vector_store")
UPLOADED_DOCS_PATH = os.path.join(BASE_DIR, "data", "uploaded_docs")
SAMPLE_DOCS_PATH = os.path.join(BASE_DIR, "data", "sample_docs")
HISTORY_PATH = os.path.join(BASE_DIR, "data", "history", "chat_history.json")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K_RETRIEVAL = 4
SIMILARITY_THRESHOLD = 0.3

LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 2048
LLM_TOP_P = 0.9

EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
LLM_MODEL_NAME = "Qwen/Qwen2-7B-Instruct"

PROMPT_TEMPLATE = """你是一个专业的汽车知识问答助手。请仅根据以下检索到的参考资料回答用户的问题，如果参考资料中没有相关内容，请明确告知"抱歉，知识库中暂未收录相关内容，无法为您解答。"

【参考资料】
{context}

【用户问题】
{question}

【回答要求】
1. 回答内容必须完全基于参考资料，禁止编造参考资料中没有的信息
2. 回答要准确、专业、条理清晰
3. 如果参考资料中有矛盾的内容，以最新资料为准
4. 尽量用简洁明了的语言回答

【你的回答】"""

RAG_PROMPT_TEMPLATE = """你是一个专业的汽车知识问答助手。请仅根据以下检索到的参考资料回答用户的问题，如果参考资料中没有相关内容，请明确告知"抱歉，知识库中暂未收录相关内容，无法为您解答。"

【参考资料】
{context}

【历史对话】
{chat_history}

【用户问题】
{question}

【回答要求】
1. 回答内容必须完全基于参考资料，禁止编造参考资料中没有的信息
2. 回答要准确、专业、条理清晰
3. 如果参考资料中有矛盾的内容，以最新资料为准
4. 尽量用简洁明了的语言回答
5. 可以参考历史对话中的上下文信息

【你的回答】"""

SUPPORTED_DOC_TYPES = [".txt", ".md", ".pdf"]
