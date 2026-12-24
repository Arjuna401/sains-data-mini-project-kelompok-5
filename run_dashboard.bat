@echo off
title Dashboard Deteksi Dini Risiko Stroke - Kelompok 5
cd /d "%~dp0"

if exist ".venv\Scripts\streamlit.exe" (
    echo Menjalankan Dashboard Web Lokal menggunakan .venv...
    ".venv\Scripts\streamlit.exe" run dashboard\app.py
) else (
    echo Menjalankan Dashboard Web Lokal menggunakan Python sistem...
    streamlit run dashboard\app.py
)
pause
