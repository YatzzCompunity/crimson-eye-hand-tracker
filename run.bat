@echo off
title Crimson Eye Hand Tracker
cd /d "%~dp0"
set LOG=run.log
echo ==== Crimson Eye - %date% %time% ==== > "%LOG%"

REM Cek Python beneran (bukan stub Microsoft Store yang cuma buka Store)
set PY=python
python --version >>"%LOG%" 2>&1
if errorlevel 1 (
  py --version >>"%LOG%" 2>&1
  if errorlevel 1 (
    echo Python belum terinstall di laptop ini. >>"%LOG%"
    echo.
    echo  Python belum terinstall di laptop ini.
    echo  Download dulu di https://www.python.org/downloads/
    echo  Pas install, CENTANG "Add Python to PATH".
    echo.
    echo  (Detail ada di file run.log di folder ini)
    start https://www.python.org/downloads/
    pause
    exit /b 1
  )
  set PY=py
)
echo Python ketemu, pakai: %PY% >>"%LOG%"

REM Bikin virtual environment kalau belum ada (sekali aja)
if not exist ".venv\Scripts\python.exe" (
  echo Bikin virtual environment dulu (sekali aja)...
  %PY% -m venv .venv >>"%LOG%" 2>&1
  if errorlevel 1 (
    echo Gagal bikin virtual environment. Cek file run.log di folder ini.
    pause
    exit /b 1
  )
)

REM Install dependency (sekali aja, agak lama pertama kali)
echo Install dependency (sekali aja, tunggu bentar)...
".venv\Scripts\python.exe" -m pip install --upgrade pip >>"%LOG%" 2>&1
".venv\Scripts\python.exe" -m pip install -r requirements.txt >>"%LOG%" 2>&1
if errorlevel 1 (
  echo Install dependency gagal. Cek file run.log di folder ini.
  pause
  exit /b 1
)

echo.
echo Jalanin Crimson Eye...
".venv\Scripts\python.exe" crimson_eye_hand.py >>"%LOG%" 2>&1
echo Program keluar dengan kode: %errorlevel% >>"%LOG%"

echo.
echo Program selesai / ketutup. Tekan tombol apa aja buat nutup jendela ini.
echo Kalau matanya tidak muncul, buka file run.log di folder ini.
pause
