@echo off
rem Starts MonteCarlo Lab on this computer and opens it in the browser. Close the two windows to stop it.
rem   start.cmd        replays a stored day
rem   start.cmd live   today's market (needs Alpaca market-data keys in .env)
setlocal
cd /d "%~dp0"
set "PATH=%~dp0web\.node\node-v26.15.0-win-x64;%PATH%"
if /i "%~1"=="live" (
  set MCLAB_MODE=live
  set MCLAB_DATA_DIR=data/live
)
start "MonteCarlo Lab - data server" cmd /k .venv\Scripts\python.exe -m mclab.api
start "MonteCarlo Lab - website" /d "%~dp0web" cmd /k npm run dev
timeout /t 12 /nobreak >nul
start "" http://localhost:3000
