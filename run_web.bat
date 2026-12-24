@echo off
title Stroke Risk Analytics Web Portal - Kelompok 5
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    echo Menjalankan Website Full-Stack di http://localhost:8000 ...
    start "" "http://localhost:8000"
    ".venv\Scripts\python.exe" web\server.py
) else (
    echo Menjalankan Website Full-Stack menggunakan Python sistem...
    start "" "http://localhost:8000"
    python web\server.py
)
pause
