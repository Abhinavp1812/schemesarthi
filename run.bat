@echo off
REM Double-click to run SchemeSarthi locally: starts the server and opens the browser.
cd /d "%~dp0"

if not exist venv\Scripts\python.exe (
  echo [!] venv not found. First time setup:
  echo     python -m venv venv
  echo     venv\Scripts\pip install -r requirements.txt
  pause & exit /b 1
)
if not exist .env (
  echo [!] .env not found. Copy .env.example to .env and fill in the Azure endpoint and key.
  pause & exit /b 1
)
if not exist data\schemes.db (
  echo [!] data\schemes.db not found. Build it once:  venv\Scripts\python -m app.crawl  then  -m app.index
  pause & exit /b 1
)

echo SchemeSarthi -^> http://localhost:8000   (close this window to stop)
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8000"
venv\Scripts\python.exe -m uvicorn main:app --port 8000
