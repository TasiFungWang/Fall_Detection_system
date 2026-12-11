@echo off
cd /d "%~dp0"
where python >nul 2>&1 || (echo Activate conda fall first & pause & exit /b 1)
python launch_system.py %*
pause
