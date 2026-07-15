@echo off
REM start_rap.bat — double-click to launch the local Rap Lyrics web app.
REM Starts the server, waits a moment for it to boot, then opens your browser.

cd /d "%~dp0"

echo Starting the Rap Lyrics app...
start "" http://127.0.0.1:7860

python rap_app.py

REM If the window closes instantly, run this file from a terminal to see the error.
pause
