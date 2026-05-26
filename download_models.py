import os
import sys
import ssl
import urllib3

ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''

from huggingface_hub import snapshot_download

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)

EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
EMBEDDING_MODEL_LOCAL = os.path.join(MODELS_DIR, "bge-small-zh-v1.5")

LLM_MODEL = "Qwen/Qwen2-7B-Instruct"
LLM_MODEL_LOCAL = os.path.join(MODELS_DIR, "qwen2-7b-instruct")

def download_embedding_model():
    print("=" * 60)
    print(f"[1/2] 正在下载嵌入模型: {EMBEDDING_MODEL}")
    print("=" * 60)
    try:
        if os.path.exists(EMBEDDING_MODEL_LOCAL) and len(os.listdir(EMBEDDING_MODEL_LOCAL)) > 0:
            print(f"模型已存在，跳过下载: {EMBEDDING_MODEL_LOCAL}")
            return True
        snapshot_download(
            repo_id=EMBEDDING_MODEL,
            local_dir=EMBEDDING_MODEL_LOCAL,
        )
        print(f"嵌入模型下载完成: {EMBEDDING_MODEL_LOCAL}")
        return True
    except Exception as e:
        print(f"嵌入模型下载失败: {str(e)}")
        return False

def download_llm_model():
    print("\n" + "=" * 60)
    print(f"[2/2] 正在下载大语言模型: {LLM_MODEL}")
    print("=" * 60)
    print("注意：此模型约15GB，下载时间较长，请耐心等待...")
    try:
        if os.path.exists(LLM_MODEL_LOCAL) and len(os.listdir(LLM_MODEL_LOCAL)) > 0:
            print(f"模型已存在，跳过下载: {LLM_MODEL_LOCAL}")
            return True
        snapshot_download(
            repo_id=LLM_MODEL,
            local_dir=LLM_MODEL_LOCAL,
        )
        print(f"大语言模型下载完成: {LLM_MODEL_LOCAL}")
        return True
    except Exception as e:
        print(f"大语言模型下载失败: {str(e)}")
        return False

def main():
    print("=" * 60)
    print("  汽车知识智能问答系统 - 模型下载")
    print("=" * 60)
    print()

    success_count = 0

    if download_embedding_model():
        success_count += 1

    if download_llm_model():
        success_count += 1

    print("\n" + "=" * 60)
    print(f"  下载完成: {success_count}/2 个模型")
    print("=" * 60)

    if success_count == 2:
        print("\n所有模型下载完成！现在可以运行 app.py 启动系统了。")
    else:
        print("\n部分模型下载失败，请检查网络连接后重试。")
        sys.exit(1)

if __name__ == "__main__":
    main()
