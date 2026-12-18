@echo off
setlocal
cd /d "%~dp0"
cd ambos_backend
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)
echo Installing dependencies...
.\venv\Scripts\python.exe -m pip install -e . -q
echo Starting AMOS backend...
start "" powershell -WindowStyle Minimized -Command "& {.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000; Read-Host 'Press Enter to close...'}"
timeout /t 5 /nobreak >nul

echo Waiting for server health check...
:check
powershell -Command "try { $resp = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2; if ($resp.StatusCode -eq 200) { exit 0 } } catch { exit 1 }"
if errorlevel 1 (
    timeout /t 1 /nobreak >nul
    goto check
)

echo Server is healthy. Opening UI...
start "" "http://127.0.0.1:8000"