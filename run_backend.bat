@echo off
title ClarICU FastAPI Production Server
echo ========================================================
echo   ClarICU: FastAPI Production REST Server
echo   Authors: Ayush Upadhyay & Tanistha Keshri
echo ========================================================
echo.
echo Launching FastAPI Server on http://127.0.0.1:8000 ...
echo Swagger UI will be available at: http://127.0.0.1:8000/docs
echo.
cd /d "%~dp0"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
pause
