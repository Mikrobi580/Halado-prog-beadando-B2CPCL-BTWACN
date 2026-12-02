@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === AI szinkron - telepites Windowsra ===

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo [1/3] ffmpeg telepitese winget-tel...
  winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
  echo.
  echo FONTOS: zard be ezt az ablakot, es inditsd ujra a telepites.bat-ot,
  echo hogy a Windows megtalalja az ujonnan telepitett ffmpeg-et.
  pause
  exit /b
)

py -3.11 --version >nul 2>nul
if errorlevel 1 (
  echo [2/3] Python 3.11 telepitese winget-tel...
  winget install -e --id Python.Python.3.11 --accept-package-agreements --accept-source-agreements
  echo.
  echo FONTOS: zard be ezt az ablakot, es inditsd ujra a telepites.bat-ot.
  pause
  exit /b
)

echo [3/3] Python-csomagok telepitese (ez sokaig tarthat)...
if not exist .venv py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

nvidia-smi >nul 2>nul
if not errorlevel 1 (
  echo NVIDIA videokartya talalva: CUDA-s PyTorch telepitese...
  pip install "torch>=2.1,<2.9" "torchaudio>=2.1,<2.9" --index-url https://download.pytorch.org/whl/cu126
  findstr /b "DEVICE=" .env >nul 2>nul || echo DEVICE=cuda>> .env
)

pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo HIBA a csomagok telepitesekor. Masold be a fenti hibauzenetet Claude-nak.
  pause
  exit /b 1
)
echo.
echo Kesz! Inditas: dupla kattintas az inditas.bat-ra.
pause
