@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist .venv (
  echo Elobb futtasd a telepites.bat-ot!
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
echo A felulet par masodperc mulva megnyilik a bongeszoben: http://127.0.0.1:7860
echo Leallitas: Ctrl+C, vagy zard be ezt az ablakot.
start "" cmd /c "timeout /t 20 >nul & start http://127.0.0.1:7860"
python app.py
pause
