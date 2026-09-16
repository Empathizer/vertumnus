@echo off
setlocal
set "ROOT=%~dp0"

REM Start the Python backend with no console window (pythonw.exe). Must run
REM with the backend folder as the working directory -- "python -m
REM server.ws_server" resolves the "server" package relative to cwd, not
REM to this script's own location.
cd /d "%ROOT%backend"
start "Vertumnus Backend" "%ROOT%backend\venv\Scripts\pythonw.exe" -m server.ws_server

REM Give the backend a moment to bind its websocket port before the
REM frontend's first connection attempt -- not strictly required (the
REM frontend auto-reconnects on its own), just avoids the initial "backend
REM disconnected" flash on a slow machine.
timeout /t 2 /nobreak >nul

start "" "%ROOT%frontend\src-tauri\target\release\vertumnus.exe"
