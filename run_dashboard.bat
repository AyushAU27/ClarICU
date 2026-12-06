@echo off
title ClarICU Clinical Terminal Dashboard
echo ========================================================
echo   ClarICU: Clinical Early Warning Terminal
echo   Authors: Ayush Upadhyay & Tanistha Keshri
echo ========================================================
echo.
echo Launching Streamlit Dashboard on http://localhost:8501 ...
echo.
cd /d "%~dp0"
python -m streamlit run dashboard\app.py
pause
