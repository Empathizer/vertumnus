@echo off
REM Usage: call tools\install_python.bat 3.10
REM Installs Python <ver> so that "py -<ver>" finds it. Exit codes:
REM   0 = installed and usable right now
REM   2 = installed, but this terminal must be reopened first
REM   1 = install failed
REM
REM Tries the newer Python Install Manager first ("py install <ver>", the
REM fix its own error message suggests) - on machines that have it, a
REM winget/python.org install may not be what its py.exe looks at. Falls
REM back to winget for machines with the classic py launcher.

echo Trying: py install %1
py install %1
call "%~dp0check_python.bat" %1
if not errorlevel 1 (
    echo Python %1 installed.
    exit /b 0
)

echo Trying: winget install Python.Python.%1
winget install --id Python.Python.%1 -e --accept-source-agreements --accept-package-agreements
if errorlevel 1 exit /b 1
call "%~dp0check_python.bat" %1
if not errorlevel 1 exit /b 0
exit /b 2
