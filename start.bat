@echo off
echo ============================================
echo   汽车知识智能问答系统 - 启动脚本
echo ============================================
echo.

echo [1/2] 检查Python环境...
python --version
if %errorlevel% neq 0 (
    echo 错误：未找到Python，请先安装Python 3.8+
    pause
    exit /b 1
)

echo.
echo [2/2] 启动Streamlit应用...
echo.
echo 启动成功后，请在浏览器中访问 http://localhost:8501
echo 按 Ctrl+C 停止服务
echo.

streamlit run app.py --server.port=8501

pause
