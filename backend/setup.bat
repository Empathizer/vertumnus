@echo off
REM Vertumnus backend setup - Windows 11, Python 3.10.11.
REM NVIDIA GPU: CUDA 12.8 torch (sm_120 / RTX 5060 Ti). AMD or no GPU: CPU torch
REM (AMD's ROCm wheels need Python 3.11+; Seed-VC gets the AMD GPU instead, via
REM seed-vc-realtime\setup.bat). GPU auto-detected by tools\detect_gpu.bat.
setlocal enabledelayedexpansion

REM Always operate relative to this script's own location, regardless of
REM where it's invoked from (e.g. called from the root setup.bat via
REM "call backend\setup.bat" without a preceding cd).
cd /d "%~dp0"

echo === Checking for Python 3.10 ===
REM Checks the version Python prints, not py.exe's exit code - see
REM tools\check_python.bat for why "py -3.10 --version" isn't reliable.
call "%~dp0..\tools\check_python.bat" 3.10
if errorlevel 1 (
    echo ERROR: Python 3.10 not found via "py -3.10". Install it with
    echo "py install 3.10" ^(newer Python Install Manager^) or from
    echo https://www.python.org/downloads/release/python-31011/ then re-run.
    exit /b 1
)

echo === Creating venv ===
py -3.10 -m venv venv
REM Check the result, not the exit code - same py.exe caveat as above.
if not exist venv\Scripts\python.exe (
    echo ERROR: venv creation failed.
    exit /b 1
)

call venv\Scripts\activate.bat

echo === Upgrading pip for the PyTorch install ===
REM Torch goes in with a CURRENT pip: pip 23.x rejects download.pytorch.org's
REM typing_extensions wheel ("inconsistent Name" metadata), falls back to its
REM sdist, can't build that from the torch-only index, and the whole torch
REM install fails. pip is pinned down for fairseq only AFTER torch is in.
python -m pip install --upgrade pip

echo === Detecting GPU ===
if not defined VERTUMNUS_GPU call "%~dp0..\tools\detect_gpu.bat"
if /i "%VERTUMNUS_GPU%"=="nvidia" goto :torch_nvidia
goto :torch_cpu

:torch_nvidia
echo === Installing PyTorch (cu128 STABLE) ===
echo NOTE: sm_120 (RTX 5060 Ti / Blackwell) requires a cu128 build of torch 2.7+.
echo Do NOT install torch from requirements.txt.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

REM If the stable line above does not yet support sm_120 on your system, comment the
REM stable install above and uncomment the nightly line below instead:
REM pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
set "BACKEND_GPU_EXPECT=nvidia"
goto :torch_done

:torch_cpu
echo === Installing PyTorch (CPU build) ===
if /i "%VERTUMNUS_GPU%"=="amd" (
    echo NOTE: AMD GPU detected. AMD's ROCm PyTorch for Windows needs Python 3.11+,
    echo but this backend must stay on Python 3.10 for fairseq/RVC - so the backend
    echo gets a CPU-only torch and RVC runs on the CPU. Seed-VC still uses the AMD
    echo GPU: it has its own Python 3.12 venv, set up by seed-vc-realtime\setup.bat.
)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
set "BACKEND_GPU_EXPECT=cpu"

:torch_done
python -c "import torch" 2>nul
if errorlevel 1 (
    echo ERROR: PyTorch install failed - see output above.
    exit /b 1
)

echo === Setting pip version ===
REM fairseq==0.12.2 depends on omegaconf<2.1, whose published wheels have
REM malformed version metadata that pip>=24.1 refuses to resolve. Pin below
REM that line rather than using the latest pip.
python -m pip install "pip<24.1"

echo === Installing remaining backend dependencies ===
pip install -r requirements.txt

echo === Running GPU check ===
python check_gpu.py --expect %BACKEND_GPU_EXPECT%

echo.
echo Setup complete. If check_gpu.py did NOT print "GPU CHECK PASSED", see the
echo instructions it printed.
endlocal
