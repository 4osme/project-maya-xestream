@echo off
rem Project Maya - XeStream (Intel Arc SYCL / XMX) launcher for Windows.
rem First run checks prerequisites, builds maya-qwen4-sycl.exe from source if missing
rem (or reports every missing build/runtime dependency with install instructions),
rem prepares a private .venv with tiktoken, and starts the OpenAI-compatible server.
rem Run START-XESTREAM.bat --help for options.
setlocal EnableExtensions EnableDelayedExpansion
title Project Maya - XeStream (Intel Arc SYCL)
cd /d "%~dp0"

if /i "%~1"=="--help" goto :usage
if /i "%~1"=="-h" goto :usage
if "%~1"=="/?" goto :usage

rem ---- 1. Check for pre-built binary ----
set "XESTREAM_BIN_FOUND="
if defined XESTREAM_BIN (
  if exist "%XESTREAM_BIN%" set "XESTREAM_BIN_FOUND=%XESTREAM_BIN%"
)
if not defined XESTREAM_BIN_FOUND if exist "%~dp0build-sycl-win\maya-qwen4-sycl.exe" (
  set "XESTREAM_BIN_FOUND=%~dp0build-sycl-win\maya-qwen4-sycl.exe"
)
if not defined XESTREAM_BIN_FOUND if exist "%~dp0build-sycl\maya-qwen4-sycl.exe" (
  set "XESTREAM_BIN_FOUND=%~dp0build-sycl\maya-qwen4-sycl.exe"
)
if not defined XESTREAM_BIN_FOUND if exist "%~dp0maya-qwen4-sycl.exe" (
  set "XESTREAM_BIN_FOUND=%~dp0maya-qwen4-sycl.exe"
)

rem ---- 2. Try loading Intel oneAPI environment (for runtime DLLs and/or icx build) ----
set "ONEAPI_SETVARS="
if defined ONEAPI_ROOT if exist "%ONEAPI_ROOT%\setvars.bat" set "ONEAPI_SETVARS=%ONEAPI_ROOT%\setvars.bat"
if not defined ONEAPI_SETVARS if exist "%ProgramFiles(x86)%\Intel\oneAPI\setvars.bat" set "ONEAPI_SETVARS=%ProgramFiles(x86)%\Intel\oneAPI\setvars.bat"
if not defined ONEAPI_SETVARS if exist "%ProgramFiles%\Intel\oneAPI\setvars.bat" set "ONEAPI_SETVARS=%ProgramFiles%\Intel\oneAPI\setvars.bat"

where icx >nul 2>nul
if errorlevel 1 (
  if defined ONEAPI_SETVARS (
    echo [XeStream] Loading Intel oneAPI environment...
    call "!ONEAPI_SETVARS!" --force >nul 2>nul
  )
)

rem ---- 3. Check Intel GPU Level Zero runtime ----
set "MISSING_RUNTIME=0"
if not exist "%SystemRoot%\System32\ze_loader.dll" (
  where ze_loader.dll >nul 2>nul
  if errorlevel 1 set "MISSING_RUNTIME=1"
)

rem ---- 4. Check Python 3.10+ (64-bit) ----
call :findpy

rem ---- 5. If binary is missing, verify ALL build dependencies before building ----
if defined XESTREAM_BIN_FOUND goto :check_runtime_only

echo.
echo [XeStream] maya-qwen4-sycl.exe was not found in build-sycl-win\, build-sycl\, or repo root.
echo [XeStream] Checking source-build dependencies for Intel Arc SYCL...

set "MISSING_COUNT=0"
set "HAS_ICX=1"
set "HAS_CMAKE=1"
set "HAS_NINJA=1"
set "HAS_MSVC=1"
set "HAS_OCLOC=1"

where icx >nul 2>nul
if errorlevel 1 (
  set "HAS_ICX=0"
  set /a MISSING_COUNT+=1
)

where cmake >nul 2>nul
if errorlevel 1 (
  set "HAS_CMAKE=0"
  set /a MISSING_COUNT+=1
)

where ninja >nul 2>nul
if errorlevel 1 (
  set "HAS_NINJA=0"
  set /a MISSING_COUNT+=1
)

call :check_msvc
if "!HAS_MSVC!"=="0" (
  set /a MISSING_COUNT+=1
)

where ocloc >nul 2>nul
if errorlevel 1 (
  set "HAS_OCLOC=0"
)

if not defined PY (
  set /a MISSING_COUNT+=1
)

if "!MISSING_RUNTIME!"=="1" (
  set /a MISSING_COUNT+=1
)

if !MISSING_COUNT! GTR 0 goto :report_missing_deps

echo [XeStream] All required build dependencies found. Building maya-qwen4-sycl.exe from source...
set "BUILD_PS_ARGS=-BuildDir build-sycl-win"
if "!HAS_OCLOC!"=="0" (
  echo [XeStream] Note: Intel ocloc not found in PATH; building with -NoAot ^(SPIR-V JIT mode^).
  echo [XeStream]       Install Intel Graphics Compute Runtime / ocloc later for faster AOT startup.
  set "BUILD_PS_ARGS=!BUILD_PS_ARGS! -NoAot"
)
if defined XESTREAM_BMG_DEVICES (
  set "BUILD_PS_ARGS=!BUILD_PS_ARGS! -Devices %XESTREAM_BMG_DEVICES%"
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_windows_sycl.ps1" !BUILD_PS_ARGS!
if errorlevel 1 (
  echo.
  echo [XeStream] ERROR: Source build failed. See compiler output above.
  echo [XeStream]        Manual build command:
  echo [XeStream]          powershell -ExecutionPolicy Bypass -File scripts\build_windows_sycl.ps1
  echo.
  pause
  exit /b 1
)

if exist "%~dp0build-sycl-win\maya-qwen4-sycl.exe" (
  set "XESTREAM_BIN_FOUND=%~dp0build-sycl-win\maya-qwen4-sycl.exe"
) else (
  echo [XeStream] ERROR: Build finished but build-sycl-win\maya-qwen4-sycl.exe was not created.
  pause
  exit /b 1
)
goto :prepare_venv

:check_runtime_only
set "MISSING_COUNT=0"
if not defined PY set /a MISSING_COUNT+=1
if "!MISSING_RUNTIME!"=="1" set /a MISSING_COUNT+=1
if !MISSING_COUNT! GTR 0 goto :report_missing_runtime
goto :prepare_venv

:report_missing_deps
echo.
echo ============================================================================
echo  XeStream ^(Intel Arc SYCL^) cannot build maya-qwen4-sycl.exe yet.
echo  The following required dependencies are missing:
echo ============================================================================
echo.
if "!HAS_ICX!"=="0" (
  echo  [MISSING] Intel oneAPI DPC++/C++ Compiler ^(icx^)
  echo            Install Intel oneAPI Base Toolkit ^(includes SYCL/ESIMD runtime^):
  echo              https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html
  echo            ^(or run from "Intel oneAPI command prompt for Intel 64 for Visual Studio"^)
  echo.
)
if "!HAS_MSVC!"=="0" (
  echo  [MISSING] Visual Studio C++ Build Tools ^(MSVC linker and CRT headers^)
  echo            Install with "Desktop development with C++" workload:
  echo              winget install -e --id Microsoft.VisualStudio.2022.BuildTools
  echo.
)
if "!HAS_CMAKE!"=="0" (
  echo  [MISSING] CMake ^(3.24+^)
  echo              winget install -e --id Kitware.CMake
  echo.
)
if "!HAS_NINJA!"=="0" (
  echo  [MISSING] Ninja build system
  echo              winget install -e --id Ninja-build.Ninja
  echo.
)
if "!MISSING_RUNTIME!"=="1" (
  echo  [MISSING] Intel Arc Graphics Driver / Level Zero runtime ^(ze_loader.dll^)
  echo            Install the latest Intel Arc ^& Iris Xe Graphics Driver:
  echo              https://www.intel.com/content/www/us/en/download/785597/
  echo.
)
if not defined PY (
  echo  [MISSING] 64-bit Python 3.10 or newer ^(with venv/pip^)
  echo              winget install -e --id Python.Python.3.12 --scope user
  echo            or https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^)
  echo.
)
if "!HAS_OCLOC!"=="0" (
  echo  [OPTIONAL] Intel ocloc ^(for Battlemage AOT compilation; JIT fallback is used if omitted^)
  echo             Included with Intel oneAPI Base Toolkit / Intel Graphics Driver SDK.
  echo.
)
echo  After installing the missing items, double-click START-XESTREAM.bat again
echo  ^(or place a pre-built maya-qwen4-sycl.exe in build-sycl-win\ or build-sycl\^).
echo ============================================================================
echo.
pause
exit /b 1

:report_missing_runtime
echo.
echo ============================================================================
echo  Found binary: !XESTREAM_BIN_FOUND!
echo  However, the following runtime prerequisites are missing:
echo ============================================================================
echo.
if "!MISSING_RUNTIME!"=="1" (
  echo  [MISSING] Intel Arc Graphics Driver / Level Zero runtime ^(ze_loader.dll^)
  echo            Install the latest Intel Arc ^& Iris Xe Graphics Driver:
  echo              https://www.intel.com/content/www/us/en/download/785597/
  echo.
)
if not defined PY (
  echo  [MISSING] 64-bit Python 3.10 or newer ^(with venv/pip^)
  echo              winget install -e --id Python.Python.3.12 --scope user
  echo            or https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^)
  echo.
)
echo  Install the missing items above, then run START-XESTREAM.bat again.
echo ============================================================================
echo.
pause
exit /b 1

rem ---- 6. Prepare private .venv and install tiktoken if needed ----
:prepare_venv
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m pip --version >nul 2>nul || rmdir /s /q .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo [XeStream] Creating private Python environment in .venv ...
  %PY% -m venv .venv
  if not exist ".venv\Scripts\python.exe" (
    echo [XeStream] ERROR: Could not create Python environment in .venv
    pause
    exit /b 1
  )
)

".venv\Scripts\python.exe" -c "import jinja2" >nul 2>nul
if errorlevel 1 (
  echo [XeStream] Installing required Python package ^(jinja2^) into .venv ...
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --quiet jinja2
  if errorlevel 1 (
    echo [XeStream] ERROR: Failed to install jinja2 into .venv. Check internet connection.
    pause
    exit /b 1
  )
)

rem ---- 7. Check whether user already passed --pack / --binary / --legacy-server on CLI ----
set "USER_HAS_PACK=0"
set "USER_HAS_BINARY=0"
set "USE_LEGACY_SERVER=0"
for %%A in (%*) do (
  if /i "%%~A"=="--pack" set "USER_HAS_PACK=1"
  if /i "%%~A"=="--binary" set "USER_HAS_BINARY=1"
  if /i "%%~A"=="--legacy-server" set "USE_LEGACY_SERVER=1"
)

if "%USER_HAS_PACK%"=="1" goto :launch_server

rem ---- 8. Resolve XeStream pack directory (supports direct pack or HF multi-variant root) ----
set "PACK_DIR="
if defined XESTREAM_PACK (
  set "PACK_DIR=%XESTREAM_PACK%"
  call :strip_trailing_slash PACK_DIR
)

if not defined PACK_DIR (
  set "FOUND_COUNT=0"
  for %%R in ("." "models" "packs" "..\models" "..\..\models") do (
    if exist "%%~R" (
      for /d %%D in ("%%~R\*") do (
        if exist "%%~fD\weights.bin" if exist "%%~fD\index.txt" (
          set /a FOUND_COUNT+=1
          set "FOUND_!FOUND_COUNT!=%%~fD"
        )
        for /d %%S in ("%%~fD\*") do (
          if exist "%%~fS\weights.bin" if exist "%%~fS\index.txt" (
            set /a FOUND_COUNT+=1
            set "FOUND_!FOUND_COUNT!=%%~fS"
          )
        )
      )
    )
  )
  if !FOUND_COUNT! EQU 1 (
    set "PACK_DIR=!FOUND_1!"
  ) else if !FOUND_COUNT! GTR 1 (
    echo.
    echo [XeStream] Multiple XeStream packs detected:
    for /l %%I in (1,1,!FOUND_COUNT!) do echo   %%I^) !FOUND_%%I!
    echo.
    set /p "PICK=Select pack number [1-!FOUND_COUNT!] (default 1): "
    if not defined PICK set "PICK=1"
    call set "PACK_DIR=%%FOUND_!PICK!%%"
  )
)

if not defined PACK_DIR (
  echo.
  echo [XeStream] No XeStream pack ^(weights.bin + index.txt^) found in .\ , .\models\ , .\packs\ , or ..\..\models\ .
  echo            Enter the path to a XeStream pack OR HuggingFace repo folder ^(e.g. ...\qwen4-35b-a3b-xestream^):
  set /p "PACK_DIR=Pack path: "
  if defined PACK_DIR set "PACK_DIR=!PACK_DIR:"=!"
)

if not defined PACK_DIR (
  echo [XeStream] No pack directory specified. Pass --pack ^<dir^> or set XESTREAM_PACK.
  pause
  exit /b 1
)

call :strip_trailing_slash PACK_DIR

rem If user pointed to a HuggingFace multi-variant repo root (e.g. qwen4-35b-a3b-xestream containing xestream-m, xestream-s), pick a variant
if not exist "!PACK_DIR!\weights.bin" (
  set "VAR_COUNT=0"
  for /d %%S in ("!PACK_DIR!\*") do (
    if exist "%%~fS\weights.bin" if exist "%%~fS\index.txt" (
      set /a VAR_COUNT+=1
      set "VAR_!VAR_COUNT!=%%~fS"
      set "VAR_NAME_!VAR_COUNT!=%%~nxS"
    )
  )
  if !VAR_COUNT! EQU 1 (
    set "PACK_DIR=!VAR_1!"
    echo [XeStream] Auto-selected variant: !PACK_DIR!
  ) else if !VAR_COUNT! GTR 1 (
    echo.
    echo [XeStream] Multiple variants found in "!PACK_DIR!":
    for /l %%I in (1,1,!VAR_COUNT!) do echo   %%I^) !VAR_NAME_%%I!
    echo.
    set /p "VPICK=Select variant [1-!VAR_COUNT!] (default 1): "
    if not defined VPICK set "VPICK=1"
    call set "PACK_DIR=%%VAR_!VPICK!%%"
  )
)

if not exist "!PACK_DIR!\weights.bin" (
  echo [XeStream] ERROR: weights.bin not found in "!PACK_DIR!"
  pause
  exit /b 1
)
if not exist "!PACK_DIR!\index.txt" (
  echo [XeStream] ERROR: index.txt not found in "!PACK_DIR!"
  pause
  exit /b 1
)

:launch_server
if not defined ONEAPI_DEVICE_SELECTOR set "ONEAPI_DEVICE_SELECTOR=level_zero:gpu"
if not defined SYCL_CACHE_PERSISTENT set "SYCL_CACHE_PERSISTENT=1"
if not defined XESTREAM_HOST set "XESTREAM_HOST=127.0.0.1"
if not defined XESTREAM_PORT set "XESTREAM_PORT=8080"
if not defined XESTREAM_CONTEXT set "XESTREAM_CONTEXT=65536"
if not defined XESTREAM_PREFILL_BATCH set "XESTREAM_PREFILL_BATCH=2048"
if not defined XESTREAM_EFFORT set "XESTREAM_EFFORT=high"
if not defined XESTREAM_EXTRA_ARGS set "XESTREAM_EXTRA_ARGS=--gpus 0 --mtp --mtp-quant w4 --mtp-steps 2"

echo.
echo [XeStream] Binary  : !XESTREAM_BIN_FOUND!
if defined PACK_DIR echo [XeStream] Pack    : !PACK_DIR!
echo [XeStream] Device  : %ONEAPI_DEVICE_SELECTOR%
echo [XeStream] WebUI   : http://%XESTREAM_HOST%:%XESTREAM_PORT%/
echo [XeStream] API     : http://%XESTREAM_HOST%:%XESTREAM_PORT%/v1
echo.

if "%USE_LEGACY_SERVER%"=="1" (
  ".venv\Scripts\python.exe" -c "import tiktoken" >nul 2>nul || ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --quiet tiktoken
  ".venv\Scripts\python.exe" serve\qwen4_sycl_server.py --binary "!XESTREAM_BIN_FOUND!" --pack "!PACK_DIR!" --host "%XESTREAM_HOST%" --port "%XESTREAM_PORT%" --context "%XESTREAM_CONTEXT%" --prefill-batch "%XESTREAM_PREFILL_BATCH%" --default-reasoning-effort "%XESTREAM_EFFORT%" --device-selector "%ONEAPI_DEVICE_SELECTOR%" --extra-args "%XESTREAM_EXTRA_ARGS%"
  if errorlevel 1 pause
  exit /b %errorlevel%
)

if "%USER_HAS_PACK%"=="1" (
  ".venv\Scripts\python.exe" -c "import tiktoken" >nul 2>nul || ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --quiet tiktoken
  if "%USER_HAS_BINARY%"=="1" (
    ".venv\Scripts\python.exe" serve\qwen4_sycl_server.py %*
  ) else (
    ".venv\Scripts\python.exe" serve\qwen4_sycl_server.py --binary "!XESTREAM_BIN_FOUND!" %*
  )
  if errorlevel 1 pause
  exit /b %errorlevel%
)

rem Generate upstream Project Maya run config (maya-xestream.json) and launch full WebUI + API
".venv\Scripts\python.exe" -c "import json, os, shlex, pathlib; p = pathlib.Path(os.environ['PACK_DIR']); eff = {'xhigh':'max','high':'high','low':'low','off':'none'}.get(os.environ.get('XESTREAM_EFFORT','high').lower(), 'high'); args = ['--serve', '--pack', str(p), '--max-context', os.environ.get('XESTREAM_CONTEXT','65536'), '--prefill-batch', os.environ.get('XESTREAM_PREFILL_BATCH','2048')] + shlex.split(os.environ.get('XESTREAM_EXTRA_ARGS','')); cfg = {'exe': os.environ['XESTREAM_BIN_FOUND'], 'tokenizer': str(p), 'model_name': f'qwen4-35b-a3b-{p.name}', 'args': args, 'env': {'ONEAPI_DEVICE_SELECTOR': os.environ.get('ONEAPI_DEVICE_SELECTOR','level_zero:gpu'), 'SYCL_CACHE_PERSISTENT': os.environ.get('SYCL_CACHE_PERSISTENT','1')}, 'host': os.environ.get('XESTREAM_HOST','127.0.0.1'), 'port': int(os.environ.get('XESTREAM_PORT','8080')), 'reasoning_effort': eff, 'backend': 'intel', 'installer': {'family': 'qwen4moe', 'quant': p.name}}; pathlib.Path('maya-xestream.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')"
if errorlevel 1 (
  echo [XeStream] ERROR: Failed to write maya-xestream.json
  pause
  exit /b 1
)

".venv\Scripts\python.exe" serve\server.py --engine maya --config maya-xestream.json --host "%XESTREAM_HOST%" --port "%XESTREAM_PORT%" %*

if errorlevel 1 pause
exit /b %errorlevel%

:usage
echo.
echo Usage: START-XESTREAM.bat [qwen4_sycl_server.py options]
echo.
echo   Double-click or run without arguments to auto-detect a pack in .\ , .\models\ , or .\packs\ ,
echo   build maya-qwen4-sycl.exe from source if not built yet, and start the OpenAI-compatible server.
echo.
echo Optional environment variables:
echo   XESTREAM_PACK           Path to XeStream pack directory ^(weights.bin + index.txt^)
echo   XESTREAM_BIN            Path to pre-built maya-qwen4-sycl.exe
echo   XESTREAM_HOST           Bind address ^(default: 127.0.0.1^)
echo   XESTREAM_PORT           HTTP port ^(default: 8080^)
echo   XESTREAM_CONTEXT        Max context length ^(default: 65536^)
echo   XESTREAM_PREFILL_BATCH  Prefill batch size ^(default: 2048^)
echo   XESTREAM_EFFORT         Default reasoning_effort: xhigh^|high^|low^|off ^(default: high^)
echo   XESTREAM_EXTRA_ARGS     Extra engine flags ^(default: --gpus 0 --mtp --mtp-quant w4 --mtp-steps 2^)
echo   XESTREAM_BMG_DEVICES    AOT target list when building ^(default: bmg-g21,bmg-g31,lnl-m,arl-h^)
echo   ONEAPI_DEVICE_SELECTOR  SYCL device selector ^(default: level_zero:gpu^)
echo.
echo Examples:
echo   START-XESTREAM.bat --pack D:\models\qwen4-35b-xestream-xs-vq4d --context 131072 --extra-args "--gpus 0 --emb-host --no-vision --kv-quant i4 --mtp --mtp-quant w4 --mtp-steps 2"
echo.
exit /b 0

:findpy
set "PY="
py -3 -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3" & goto :eof
python -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python" & goto :eof
for %%V in (313 312 311 310) do (
  if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" (
    set "PY="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe""
    goto :eof
  )
)
goto :eof

:check_msvc
set "HAS_MSVC=0"
where cl >nul 2>nul
if not errorlevel 1 (
  set "HAS_MSVC=1"
  goto :eof
)
if defined VCINSTALLDIR (
  set "HAS_MSVC=1"
  goto :eof
)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do (
    if not "%%I"=="" set "HAS_MSVC=1"
  )
)
goto :eof

:strip_trailing_slash
set "_V=!%~1!"
if not defined _V goto :eof
if "!_V:~-1!"=="\" if not "!_V:~-2!"==":\" set "_V=!_V:~0,-1!"
if "!_V:~-1!"=="/" set "_V=!_V:~0,-1!"
set "%~1=!_V!"
goto :eof
