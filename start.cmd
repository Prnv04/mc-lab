@echo off
rem Starts MonteCarlo Lab on this computer and opens it in the browser. Close the two windows to stop it.
rem   start.cmd        replays a stored day
rem   start.cmd live   today's market (needs Alpaca market-data keys in .env)
setlocal
cd /d "%~dp0"
set "PATH=%~dp0web\.node\node-v26.15.0-win-x64;%PATH%"
if not defined API_PORT set API_PORT=8000
if not defined WEB_PORT set WEB_PORT=3000
for %%P in (%API_PORT% %WEB_PORT%) do (
  netstat -ano | findstr /r /c:":%%P .*LISTENING" >nul && (
    echo Port %%P is in use: an older copy is probably still running.
    echo Close its window ^(or press Ctrl+C in the terminal that runs it^), then start this again.
    if not defined NO_BROWSER pause
    exit /b 1
  )
)
if /i "%~1"=="live" (
  set MCLAB_MODE=live
  set MCLAB_DATA_DIR=data/live
)
set NEXT_PUBLIC_API=http://localhost:%API_PORT%
start "MonteCarlo Lab - data server" /min cmd /k .venv\Scripts\python.exe -m mclab.api --port %API_PORT%
start "MonteCarlo Lab - website" /min /d "%~dp0web" cmd /k "npm run build && npm start -- -p %WEB_PORT%"
echo Starting. This takes about a minute, then the site opens in your browser.
set tries=0
:wait
set /a tries+=1
if %tries% gtr 100 (
  echo It did not start within about 5 minutes. Look at the two minimized windows for the reason.
  if not defined NO_BROWSER pause
  exit /b 1
)
ping -n 4 127.0.0.1 >nul
curl -s -f -m 10 -o nul http://127.0.0.1:%API_PORT%/health || goto wait
curl -s -f -m 10 -o nul http://localhost:%WEB_PORT%/ || goto wait
if not defined NO_BROWSER start "" http://localhost:%WEB_PORT%
echo Ready: http://localhost:%WEB_PORT%
