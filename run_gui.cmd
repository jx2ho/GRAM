@echo off
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m gram.gui
if errorlevel 1 pause
