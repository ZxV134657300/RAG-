@echo off
chcp 65001 >nul
echo ========================================
echo   RAG 企业知识库系统 - 启动脚本
echo ========================================
echo.

REM 检查 Python 环境
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)

REM 检查依赖
echo 正在检查依赖...
pip install -r requirements.txt -q

REM 启动应用
echo.
echo 正在启动 RAG 企业知识库系统...
echo 默认管理员账号: admin / admin123
echo.
echo 请在浏览器中访问: http://localhost:8501
echo.
streamlit run app.py

pause
