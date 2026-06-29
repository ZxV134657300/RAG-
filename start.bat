@echo off
chcp 65001 >nul
echo ==============================
echo   RAG 智能问答系统启动中...
echo ==============================
cd /d "%~dp0"
streamlit run app.py
pause
