@echo off
echo Starting Credit Scoring backend...
echo.

:: Kill any existing Flask on port 5000
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :5000 ^| findstr LISTENING 2^>nul') do (
    echo Stopping existing process on port 5000...
    taskkill /PID %%a /F >nul 2>&1
)

:: Start Flask in background
start "" /B py -3 app.py > flask.log 2>&1

:: Wait for server to be ready
echo Waiting for server to start...
timeout /t 3 /nobreak >nul

:: Open browser
echo Opening http://127.0.0.1:5000 in browser...
start "" "http://127.0.0.1:5000"

echo.
echo Backend is running at http://127.0.0.1:5000
echo Close this window to STOP the server.
echo.
pause
