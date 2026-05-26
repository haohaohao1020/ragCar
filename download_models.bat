@echo off
echo ============================================
echo   汽车知识智能问答系统 - 模型下载脚本
echo ============================================
echo.

echo 正在安装huggingface_hub...
pip install huggingface_hub -q

echo.
echo 开始下载模型，这可能需要一些时间...
echo.

echo [1/2] 下载嵌入模型: BAAI/bge-small-zh-v1.5
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='BAAI/bge-small-zh-v1.5', local_dir='models/bge-small-zh-v1.5')"
if %errorlevel% neq 0 (
    echo 嵌入模型下载失败！
    pause
    exit /b 1
)
echo 嵌入模型下载完成！

echo.
echo [2/2] 下载大语言模型: Qwen/Qwen2-7B-Instruct
echo 注意：此模型约15GB，下载时间较长...
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2-7B-Instruct', local_dir='models/qwen2-7b-instruct')"
if %errorlevel% neq 0 (
    echo 大语言模型下载失败！
    pause
    exit /b 1
)
echo 大语言模型下载完成！

echo.
echo ============================================
echo   所有模型下载完成！
echo ============================================
echo.
echo 模型目录结构：
echo   models/
echo   ├── bge-small-zh-v1.5/    (嵌入模型)
echo   └── qwen2-7b-instruct/     (大语言模型)
echo.
echo 现在可以运行 start.bat 启动系统了！
pause
