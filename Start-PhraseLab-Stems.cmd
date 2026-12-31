@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || goto failed
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONPATH=%~dp0src"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "MODE=cuda"
if /i "%~1"=="--cpu" set "MODE=cpu"
set "PHRASELAB_REQUIRE_CUDA=1"
if "%MODE%"=="cpu" set "PHRASELAB_REQUIRE_CUDA=0"
set "V=%LOCALAPPDATA%\PhraseLab\Stems-04-%MODE%"
set "P=%V%\Scripts\python.exe"
set "REQ=requirements-stems-%MODE%.txt"
ffmpeg -hide_banner -filters 2>&1 | findstr /i rubberband >nul || goto tools
if not exist "%P%" goto install
fc /b "%REQ%" "%V%\installed.txt" >nul 2>&1 || goto install
fc /b requirements-stems.txt "%V%\common.txt" >nul 2>&1 || goto install
goto ready
:install
uv --version >nul 2>nul || goto tools
if not exist "%P%" (
    uv venv --python 3.12 "%V%"
    if errorlevel 1 goto failed
)
echo Installing the isolated %MODE% environment. GPU packages can take several GB.
uv pip install --python "%P%" -r "%REQ%"
if errorlevel 1 goto failed
copy /y "%REQ%" "%V%\installed.txt" >nul || goto failed
copy /y requirements-stems.txt "%V%\common.txt" >nul || goto failed
:ready
if /i "%~1"=="--check" goto check
"%P%" scripts\start_studio.py %*
if errorlevel 1 goto failed
exit /b 0
:check
"%P%" scripts\check_accelerators.py --full
if errorlevel 1 goto failed
pause
exit /b 0
:tools
echo Install uv and FFmpeg with the rubberband filter. Put both on PATH.
:failed
echo PhraseLab stopped. See the message above. To opt into CPU processing run Start-PhraseLab-Stems.cmd --cpu
pause
exit /b 1
