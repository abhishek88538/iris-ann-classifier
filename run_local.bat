@echo off
cd /d "%~dp0"
if exist "C:\Users\abhis\anaconda3\python.exe" (
    "C:\Users\abhis\anaconda3\python.exe" -m streamlit run streamlit_app.py
) else (
    python -m streamlit run streamlit_app.py
)
