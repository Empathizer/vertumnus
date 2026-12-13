@echo off
REM ============================================================
REM Vertumnus - one-command Windows environment setup.
REM
REM Installs every prerequisite we hit real conflicts with during
REM development (Python 3.10, Node, Rust, ffmpeg - plus Python 3.12 on
REM AMD Radeon machines), detects the GPU (tools\detect_gpu.bat), then
REM runs the backend and Seed-VC Python setups and frontend npm install.
REM
REM What this CANNOT safely automate (needs your explicit consent,
REM shows a driver-install prompt, sometimes wants a reboot):
REM   - VB-Cable (virtual microphone) - install manually, see below.
REM   - GPU driver - update manually (NVIDIA app / AMD Adrenalin) if
REM     check_gpu.py later reports a problem.
REM
REM IMPORTANT: this has not been run on real Windows hardware yet
REM (built on macOS, no Windows machine available to test against).
REM Every step below either succeeded when we hit the equivalent
REM problem on Mac, or is a best-effort winget install with a clear
REM manual fallback if the package ID is wrong/unavailable. If a
REM step fails, read the fallback instructions it prints rather than
REM assuming the whole script is broken - most likely just that one
REM package name needs adjusting for winget's current catalog.
REM ============================================================
setlocal enabledelayedexpansion

where winget >nul 2>&1
if errorlevel 1 (
    echo ERROR: winget not found. It ships with Windows 11 by default -
    echo if missing, install "App Installer" from the Microsoft Store,
    echo then re-run this script.
    exit /b 1
)

echo === Checking Python 3.10 ===
call tools\check_python.bat 3.10
if not errorlevel 1 (
    echo Python 3.10 already present.
    goto :py310_done
)
echo Python 3.10 not found - installing...
call tools\install_python.bat 3.10
if errorlevel 2 goto :reopen_terminal
if errorlevel 1 (
    echo WARNING: installing Python 3.10 failed. Install it manually, e.g.
    echo "py install 3.10" or https://www.python.org/downloads/release/python-31011/
    echo then re-run this script.
    exit /b 1
)
:py310_done

echo === Detecting GPU ===
call tools\detect_gpu.bat

if /i not "%VERTUMNUS_GPU%"=="amd" goto :py312_done
echo === Checking Python 3.12 (AMD GPU: Seed-VC's ROCm PyTorch needs it) ===
call tools\check_python.bat 3.12
if not errorlevel 1 (
    echo Python 3.12 already present.
    goto :py312_done
)
echo Python 3.12 not found - installing...
call tools\install_python.bat 3.12
if errorlevel 2 goto :reopen_terminal
if errorlevel 1 (
    echo WARNING: installing Python 3.12 failed. Install it manually, e.g.
    echo "py install 3.12" or https://www.python.org/downloads/ - for the current
    echo user only, to a path without spaces - then re-run this script.
    exit /b 1
)
:py312_done
echo === Checking Python 3.12 (AMD GPU: Seed-VC's ROCm PyTorch needs it) ===
py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    echo Python 3.12 already present.
    goto :py312_done
)
echo Python 3.12 not found - installing via winget...
winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
if errorlevel 1 (
    echo WARNING: winget install of Python 3.12 failed. Install manually from
    echo https://www.python.org/downloads/ for the current user only, to a path
    echo without spaces, then re-run this script.
    exit /b 1
)
echo Python 3.12 installed. Close and reopen this terminal so PATH picks
echo it up, then re-run this script to continue.
exit /b 0
:py312_done

echo === Checking Rust ===
where cargo >nul 2>&1
if errorlevel 1 (
    echo Rust not found - installing via winget...
    winget install --id Rustlang.Rustup -e --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo WARNING: winget install of Rust failed. Install manually from
        echo https://rustup.rs, then re-run this script.
        exit /b 1
    )
    REM The winget rustup package sometimes only installs the rustup
    REM bootstrapper without a default toolchain - cargo/rustc won't exist
    REM until a toolchain is actually installed.
    where rustup >nul 2>&1
    if not errorlevel 1 (
        rustup default stable
    )
    where cargo >nul 2>&1
    if errorlevel 1 (
        echo Rust tool installed, but cargo/rustc still aren't on PATH.
        echo Close and reopen this terminal, then run "rustup default stable"
        echo if cargo is still missing after that, then re-run this script.
        exit /b 0
    )
    echo Rust installed and ready.
) else (
    echo Rust already present.
)

echo === Checking Node.js ===
where npm >nul 2>&1
if errorlevel 1 (
    echo Node.js not found - installing via winget...
    winget install --id OpenJS.NodeJS.LTS -e --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo WARNING: winget install of Node.js failed. Install manually from
        echo https://nodejs.org ^(LTS version^), then re-run this script.
        exit /b 1
    )
    echo Node.js installed. Close and reopen this terminal for PATH changes,
    echo then re-run this script to continue.
    exit /b 0
) else (
    echo Node.js already present.
)

echo === Checking ffmpeg ===
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo ffmpeg not found - installing via winget...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo WARNING: winget install of ffmpeg failed. Install manually from
        echo https://ffmpeg.org/download.html and add it to PATH, then re-run.
        echo This only blocks mp3/m4a/ogg file-input testing, not the core app -
        echo continuing setup.
    ) else (
        echo ffmpeg installed. You may need to reopen this terminal for PATH
        echo changes to take effect.
    )
) else (
    echo ffmpeg already present.
)

echo.
echo === Setting up Python backend (venv, torch, dependencies) ===
call backend\setup.bat
if errorlevel 1 (
    echo Backend setup reported an error - see output above. Fix and re-run
    echo this script ^(it's safe to re-run; each step checks before acting^).
    exit /b 1
)

echo.
echo === Setting up Seed-VC venv (its own torch for this GPU) ===
call seed-vc-realtime\setup.bat
if errorlevel 1 (
    echo Seed-VC setup reported an error - see output above. RVC can still
    echo work without it. Fix and re-run seed-vc-realtime\setup.bat.
    set "SEEDVC_SETUP_FAILED=1"
)

echo.
echo === Installing frontend dependencies ===
cd frontend
call npm install
if errorlevel 1 (
    echo npm install failed - see output above.
    cd ..
    exit /b 1
)
cd ..

echo.
echo ============================================================
echo Automated setup complete. Two things still need YOUR action:
echo.
echo 1. VIRTUAL MICROPHONE (required, can't be silently automated -
echo    it installs a system audio driver and shows a Windows
echo    security prompt):
echo    Download and install VB-Cable from https://vb-audio.com/Cable/
echo.
echo 2. GPU CHECK - confirm both check_gpu.py runs above printed
echo    "GPU CHECK PASSED". Detected GPU type: %VERTUMNUS_GPU%
if /i "%VERTUMNUS_GPU%"=="nvidia" (
    echo    If the backend matmul crashed, switch to the nightly cu128 line
    echo    ^(see backend\setup.bat, right below the stable line^) and re-run it.
)
if /i "%VERTUMNUS_GPU%"=="amd" (
    echo    AMD: Seed-VC runs on your Radeon via ROCm; RVC runs on the CPU.
    echo    Keep the AMD Adrenalin driver up to date.
)
if /i "%VERTUMNUS_GPU%"=="cpu" (
    echo    No supported GPU found: everything runs on the CPU. Seed-VC will
    echo    be too slow for real-time; use RVC on this machine.
)
if defined SEEDVC_SETUP_FAILED (
    echo    WARNING: Seed-VC setup FAILED - see its output above.
)
echo.
echo Once both are done, run the app:
echo   Terminal 1: cd backend ^&^& venv\Scripts\activate.bat ^&^& python -m server.ws_server
echo   Terminal 2: cd frontend ^&^& npm run tauri dev
echo ============================================================
endlocal
exit /b 0

:reopen_terminal
echo Python installed. Close and reopen this terminal so PATH picks it up,
echo then re-run this script to continue.
exit /b 0
