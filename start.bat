@echo off
setlocal

REM ============================================================
REM SHSNavi Vehicle Server launcher
REM Put this file in the repository root, next to config.yaml.
REM ============================================================

cd /d "%~dp0"

set "PYTHON=%CD%\.venv\Scripts\python.exe"
set "HOST=0.0.0.0"
set "PORT=8765"

echo.
echo ============================================================
echo   SHSNavi Vehicle Server
echo ============================================================
echo   Root : %CD%
echo   Host : %HOST%
echo   Port : %PORT%
echo ============================================================
echo.

if not exist "%PYTHON%" (
    echo [ERROR] Python virtual environment was not found:
    echo         %PYTHON%
    echo.
    echo Create the virtual environment and install dependencies first.
    echo.
    pause
    exit /b 1
)

if not exist "%CD%\shsnavi_server\app.py" (
    echo [ERROR] shsnavi_server\app.py was not found.
    echo         Put start.bat in the SHSNavi Server repository root.
    echo.
    pause
    exit /b 1
)

set "PYTHONUNBUFFERED=1"

echo [START] Launching SHSNavi Vehicle Server...
echo [INFO]  Camera view: http://localhost:%PORT%/camera/view
echo [INFO]  Stop server with Ctrl+C.
echo.

"%PYTHON%" -m uvicorn shsnavi_server.app:app --host %HOST% --port %PORT%

set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo ============================================================
echo   SHSNavi Vehicle Server stopped.
echo   Exit code: %EXIT_CODE%
echo ============================================================
echo.

pause
exit /b %EXIT_CODE%
