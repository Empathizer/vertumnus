@echo off
REM ============================================================
REM seed-vc-realtime venv setup (Windows). Safe to re-run.
REM
REM Picks the right PyTorch for this machine's GPU (auto-detected by
REM tools\detect_gpu.bat, or forced with VERTUMNUS_GPU=nvidia/amd/cpu):
REM
REM   nvidia - Python 3.10 + torch 2.11.0 cu128 (CONFIRMED on RTX 5060 Ti).
REM   amd    - Python 3.12 + AMD's ROCm torch for this card's gfx target
REM            (RX 7000 / RX 9000 only). AMD's Windows ROCm wheels need
REM            Python 3.11+, which is why this venv differs from the
REM            backend's 3.10. Uses AMD's TheRock wheel indexes, trying the
REM            stable one first, then nightly. NOT yet confirmed on real
REM            hardware for Seed-VC - check the GPU check at the end.
REM   cpu    - Python 3.10 + CPU torch. Works, but far too slow for
REM            real-time Seed-VC.
REM
REM --index-url (never --extra-index-url) throughout: the latter lets pip
REM silently fall back to PyPI's CPU-only torch instead of failing.
REM ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo === Detecting GPU ===
if not defined VERTUMNUS_GPU call "%~dp0..\tools\detect_gpu.bat"

set "SEEDVC_PY=3.10"
if /i "%VERTUMNUS_GPU%"=="amd" set "SEEDVC_PY=3.12"

echo === Checking for Python %SEEDVC_PY% ===
REM Checks the version Python prints, not py.exe's exit code - see
REM tools\check_python.bat for why "py -X.Y --version" isn't reliable.
call "%~dp0..\tools\check_python.bat" %SEEDVC_PY%
if errorlevel 1 (
    echo ERROR: Python %SEEDVC_PY% not found via "py -%SEEDVC_PY%".
    echo Install it with "py install %SEEDVC_PY%" ^(newer Python Install Manager^)
    echo or "winget install --id Python.Python.%SEEDVC_PY% -e", then re-run.
    exit /b 1
)

REM Reuse an existing venv only if it's on the right Python version -
REM e.g. a 3.10 venv can't take AMD's 3.12-only ROCm wheels.
if exist venv\Scripts\python.exe (
    venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version.startswith('%SEEDVC_PY%.') else 1)"
    if errorlevel 1 (
        echo Existing venv is not Python %SEEDVC_PY% - recreating it.
        rmdir /s /q venv
    )
)
if not exist venv\Scripts\python.exe (
    echo === Creating venv with Python %SEEDVC_PY% ===
    py -%SEEDVC_PY% -m venv venv
)
REM Check the result, not the exit code - same py.exe caveat as above.
if not exist venv\Scripts\python.exe (
    echo ERROR: venv creation failed.
    exit /b 1
)

call venv\Scripts\activate.bat
python -m pip install --upgrade pip

if /i "%VERTUMNUS_GPU%"=="amd" goto :torch_amd
if /i "%VERTUMNUS_GPU%"=="nvidia" goto :torch_nvidia
goto :torch_cpu

:torch_nvidia
echo === Installing PyTorch 2.11.0 cu128 ===
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto :torch_failed
goto :deps

:torch_cpu
echo === Installing PyTorch 2.11.0 CPU build ===
echo NOTE: no supported GPU detected - Seed-VC will run on the CPU, which is
echo too slow for real-time use. RVC is the better engine on this machine.
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :torch_failed
goto :deps

:torch_amd
echo === Installing PyTorch for AMD ROCm, %VERTUMNUS_AMD_GFX% ===
echo Make sure the latest AMD Software: Adrenalin Edition driver is installed.

echo --- Attempt 1/3: AMD stable index ---
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-%VERTUMNUS_AMD_GFX%]" "torchvision[device-%VERTUMNUS_AMD_GFX%]" torchaudio
if not errorlevel 1 call :verify_rocm
if not errorlevel 1 goto :deps

echo --- Attempt 2/3: AMD nightly index ---
pip uninstall -y torch torchvision torchaudio >nul 2>&1
pip install --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ "torch[device-%VERTUMNUS_AMD_GFX%]" "torchvision[device-%VERTUMNUS_AMD_GFX%]" torchaudio
if not errorlevel 1 call :verify_rocm
if not errorlevel 1 goto :deps

echo --- Attempt 3/3: AMD nightly %VERTUMNUS_AMD_FAMILY% family index ---
pip uninstall -y torch torchvision torchaudio >nul 2>&1
pip install --pre --index-url https://rocm.nightlies.amd.com/v2/%VERTUMNUS_AMD_FAMILY%/ torch torchvision torchaudio
if not errorlevel 1 call :verify_rocm
if not errorlevel 1 goto :deps
goto :torch_failed

:deps
echo === Installing Seed-VC dependencies ===
pip install -r requirements-vertumnus.txt
if errorlevel 1 (
    echo ERROR: installing requirements-vertumnus.txt failed - see output above.
    exit /b 1
)

echo === Downloading Seed-VC models ^(~1.5 GB, first time only^) ===
REM Done here, with no time limit, so the app's first Start doesn't have to
REM download them inside its startup window. Resumes if interrupted.
python download_models.py
if errorlevel 1 (
    echo ERROR: model download failed - check the internet connection and
    echo re-run: venv\Scripts\python.exe download_models.py
    exit /b 1
)

echo === Running GPU check for the Seed-VC venv ===
python ..\backend\check_gpu.py --seedvc --expect %VERTUMNUS_GPU%
if errorlevel 1 (
    echo Seed-VC GPU check FAILED - see the checklist it printed above.
    exit /b 1
)
echo.
echo Seed-VC setup complete.
endlocal
exit /b 0

:verify_rocm
REM Fails unless the installed torch is a ROCm build that can see the GPU.
python -c "import torch, sys; ok = bool(getattr(torch.version, 'hip', None)) and torch.cuda.is_available(); print('torch', torch.__version__, '| hip', torch.version.hip, '| GPU visible:', ok); sys.exit(0 if ok else 1)"
exit /b %errorlevel%

:torch_failed
echo.
echo ERROR: could not install a working PyTorch for this GPU (%VERTUMNUS_GPU%).
if /i "%VERTUMNUS_GPU%"=="amd" (
    echo Checklist for AMD:
    echo   1. Update to the latest AMD Software: Adrenalin Edition driver, reboot.
    echo   2. Check VERTUMNUS_AMD_GFX=%VERTUMNUS_AMD_GFX% matches your card.
    echo   3. AMD's index URLs move occasionally - see "Installing PyTorch" in
    echo      https://github.com/ROCm/TheRock/blob/main/RELEASES.md
    echo   4. To fall back to CPU: set VERTUMNUS_GPU=cpu and re-run.
)
exit /b 1
