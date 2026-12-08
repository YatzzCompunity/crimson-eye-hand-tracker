@echo off
title Crimson Eye Hand Tracker
cd /d "%~dp0"

REM Cari Python (coba "python", kalau tidak ada coba "py")
set PY=python
where python >nul 2>nul
if errorlevel 1 (
  where py >nul 2>nul
  if errorlevel 1 (
    echo.
    echo  Python belum terinstall di laptop ini.
    echo  Download dulu di https://www.python.org/downloads/
    echo  Pas install, CENTANG "Add Python to PATH".
    echo.
    start https://www.python.org/downloads/
    pause
    exit /b 1
  )
  set PY=py
)

REM Bikin virtual environment kalau belum ada (sekali aja)
if not exist ".venv\Scripts\python.exe" (
  echo Bikin virtual environment dulu (sekali aja)...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo Gagal bikin virtual environment.
    pause
    exit /b 1
  )
)

REM Install dependency (sekali aja, agak lama pertama kali)
echo Install dependency (sekali aja, tunggu bentar)...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Install dependency gagal. Cek koneksi internet, terus double-click lagi.
  pause
  exit /b 1
)

echo.
echo Jalanin Crimson Eye...
".venv\Scripts\python.exe" crimson_eye_hand.py

echo.
echo Program selesai / ketutup. Tekan tombol apa aja buat nutup jendela ini.
pause >nul
