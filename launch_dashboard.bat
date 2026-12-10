@echo off
cd /d "%~dp0"
echo Starting Building Waste Watch Dashboard...
python -m streamlit run app.py
pause
