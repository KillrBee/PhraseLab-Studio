@echo off
call "%~dp0Start-PhraseLab-Stems.cmd" --check
exit /b %errorlevel%
