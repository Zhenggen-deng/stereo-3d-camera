@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3 -m venv .venv
    )
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
start "" ".venv\Scripts\pythonw.exe" -B "src\stereo_workbench.py"
exit /b 0
:failed
echo Unable to start. Install 64-bit Python with Tk support and check access to PyPI.
pause
exit /b 1
