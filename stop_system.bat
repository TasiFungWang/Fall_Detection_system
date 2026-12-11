@echo off
cd /d "%~dp0"
if not exist "monitoring\.launcher" mkdir "monitoring\.launcher"
type nul > "monitoring\.launcher\stop.request"
echo Stop requested. Check the launcher window.
