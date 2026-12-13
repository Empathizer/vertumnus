@echo off
REM ============================================================
REM Detects which PyTorch build this Windows machine needs and sets:
REM   VERTUMNUS_GPU         nvidia ^| amd ^| cpu
REM   VERTUMNUS_AMD_GFX     AMD only: GPU target, e.g. gfx1102
REM   VERTUMNUS_AMD_FAMILY  AMD only: gfx110X-all or gfx120X-all
REM
REM Deliberately has NO setlocal, so the variables reach the caller.
REM To override detection, set VERTUMNUS_GPU (and for AMD,
REM VERTUMNUS_AMD_GFX) before running setup, e.g.:
REM   set VERTUMNUS_GPU=amd
REM   set VERTUMNUS_AMD_GFX=gfx1102
REM
REM AMD is only "amd" for RDNA3/RDNA4 Radeon cards (RX 7000 / RX 9000
REM series) - the only consumer Radeons AMD's ROCm PyTorch supports on
REM Windows. Older Radeons (e.g. Radeon 625, RX 6000 and below) fall
REM back to cpu. If both NVIDIA and AMD GPUs are present, NVIDIA wins.
REM ============================================================

set "_VT_GPUFILE=%TEMP%\vertumnus_gpus.txt"
powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController).Name" > "%_VT_GPUFILE%" 2>nul
echo Graphics adapters found:
type "%_VT_GPUFILE%"

if defined VERTUMNUS_GPU goto :vendor_set

set "VERTUMNUS_GPU=cpu"
findstr /i /c:"NVIDIA" "%_VT_GPUFILE%" >nul
if not errorlevel 1 (
    set "VERTUMNUS_GPU=nvidia"
    goto :vendor_set
)
findstr /i /r /c:"Radeon.*RX 7[0-9][0-9][0-9]" /c:"Radeon.*RX 90[0-9][0-9]" /c:"Radeon PRO W7[0-9][0-9][0-9]" /c:"Radeon AI PRO R9[0-9][0-9][0-9]" "%_VT_GPUFILE%" >nul
if not errorlevel 1 set "VERTUMNUS_GPU=amd"

:vendor_set
if /i not "%VERTUMNUS_GPU%"=="amd" goto :done
if defined VERTUMNUS_AMD_GFX goto :family

REM Map the card name to its gfx target (needed to pick the right ROCm wheels).
findstr /i /r /c:"RX 76[0-9][0-9]" /c:"RX 7650" "%_VT_GPUFILE%" >nul
if not errorlevel 1 set "VERTUMNUS_AMD_GFX=gfx1102"
if defined VERTUMNUS_AMD_GFX goto :family
findstr /i /r /c:"RX 77[0-9][0-9]" /c:"RX 78[0-9][0-9]" /c:"PRO W7[5-8][0-9][0-9]" "%_VT_GPUFILE%" >nul
if not errorlevel 1 set "VERTUMNUS_AMD_GFX=gfx1101"
if defined VERTUMNUS_AMD_GFX goto :family
findstr /i /r /c:"RX 79[0-9][0-9]" /c:"PRO W79[0-9][0-9]" "%_VT_GPUFILE%" >nul
if not errorlevel 1 set "VERTUMNUS_AMD_GFX=gfx1100"
if defined VERTUMNUS_AMD_GFX goto :family
findstr /i /r /c:"RX 906[0-9]" "%_VT_GPUFILE%" >nul
if not errorlevel 1 set "VERTUMNUS_AMD_GFX=gfx1200"
if defined VERTUMNUS_AMD_GFX goto :family
findstr /i /r /c:"RX 907[0-9]" /c:"AI PRO R9[0-9][0-9][0-9]" "%_VT_GPUFILE%" >nul
if not errorlevel 1 set "VERTUMNUS_AMD_GFX=gfx1201"
if defined VERTUMNUS_AMD_GFX goto :family

echo WARNING: AMD Radeon found but its gfx target couldn't be determined from
echo its name. Set VERTUMNUS_AMD_GFX yourself ^(e.g. gfx1102 for RX 7600/7600 XT^)
echo and re-run. Falling back to CPU-only PyTorch for now.
set "VERTUMNUS_GPU=cpu"
goto :done

:family
set "VERTUMNUS_AMD_FAMILY=gfx110X-all"
if /i "%VERTUMNUS_AMD_GFX:~0,6%"=="gfx120" set "VERTUMNUS_AMD_FAMILY=gfx120X-all"

:done
del "%_VT_GPUFILE%" >nul 2>&1
set "_VT_GPUFILE="
if /i "%VERTUMNUS_GPU%"=="amd" (
    echo PyTorch target: AMD ROCm, %VERTUMNUS_AMD_GFX% / %VERTUMNUS_AMD_FAMILY%
) else (
    echo PyTorch target: %VERTUMNUS_GPU%
)
exit /b 0
