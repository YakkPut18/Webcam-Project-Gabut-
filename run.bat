@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [Setup] Membuat virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Python tidak ditemukan. Pastikan Python 3.10+ sudah terinstal.
        pause
        exit /b 1
    )
    echo [Setup] Menginstal dependensi dari requirements.txt ...
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Gagal menginstal dependensi.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" main.py %*
if errorlevel 1 pause
