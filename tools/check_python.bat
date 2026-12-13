@echo off
REM Usage: call tools\check_python.bat 3.10
REM Exits 0 only if "py -<ver>" really runs Python <ver>.
REM
REM Checks the version Python itself PRINTS, never py.exe's exit code: the
REM newer "Python Install Manager" py.exe prints
REM   [ERROR] No runtime installed that matches 3.10
REM but still exits 0, so "py -3.10 --version" falsely looked like success
REM and setup went on to install packages into the wrong Python (3.14).
py -%1 -c "import sys; print('PYVER=%%d.%%d;' %% sys.version_info[:2])" 2>nul | findstr /c:"PYVER=%1;" >nul
exit /b %errorlevel%
