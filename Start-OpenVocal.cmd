@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONPATH=%~dp0src"
set "UV_CACHE_DIR=%TEMP%\phrase-uv"
set "V=%TEMP%\OpenVocalWin"
ffmpeg -hide_banner -filters 2>&1 | findstr /i rubberband >nul || goto tools
if exist "%V%\Scripts\python.exe" (
    "%V%\Scripts\python.exe" -c "import PyQt6.QtWidgets, numpy, scipy, sounddevice, soundfile, onnxruntime, parselmouth, librosa, sklearn.ensemble" 2>nul && goto ready
)
uv --version >nul 2>nul || goto tools
if not exist "%V%\Scripts\python.exe" (
    uv venv --python 3.13 "%V%"
    if errorlevel 1 goto failed
)
uv pip install --python "%V%\Scripts\python.exe" -r requirements.txt
if errorlevel 1 goto failed
:ready
if /i "%~1"=="--setup" exit /b 0
"%V%\Scripts\python.exe" -m openvocal %*
if errorlevel 1 goto failed
exit /b 0
:tools
echo Install uv and FFmpeg with the rubberband filter and reopen the launcher.
:failed
pause
exit /b 1
