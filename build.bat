@echo off
rem Build the edgecase C29 solver on Windows (MSVC toolchain via nvcc).
rem
rem Usage (from an "x64 Native Tools Command Prompt for VS" with nvcc on PATH):
rem   build.bat                        ship set: fatbin + per-arch tuned binaries
rem                                    -> bin\c29_solver.exe + bin\c29_solver_sm_{86,89,120}.exe
rem   build.bat sm_86                  single arch -> bin\c29_solver_sm_86.exe
rem   build.bat fatbin                 multi-arch fatbin only (fast iteration)
rem   build.bat fatbin sm_86,sm_89     custom arch list
rem   build.bat all                    per-arch binaries only
rem
rem Mirrors build.sh: the fatbin embeds SASS per arch plus PTX for the highest,
rem so one binary runs on any supported (and future, via JIT) GPU. Per-arch
rem behaviour defaults come from solver\build_flags\<arch>.flags (single-arch
rem builds only; a fatbin cannot carry per-arch defines).

setlocal enabledelayedexpansion
cd /d "%~dp0"

set "NVCC=%CUDACXX%"
if "%NVCC%"=="" set "NVCC=nvcc"

rem CUDA 13.x CCCL (cuda/std) refuses MSVC's traditional preprocessor: /Zc:preprocessor selects the standard-conforming one.
rem /openmp: MSVC honors the host OpenMP passes in c29_solver.cu (WS-C walk).
set "CXXFLAGS=-O3 --std=c++17 -Xcompiler /Zc:preprocessor -Xcompiler /openmp -diag-suppress 1444 -diag-suppress 3287 -diag-suppress 550 -diag-suppress 177"
set "COUPLER_FLAGS=-maxrregcount=96 -Xptxas -flcm=cg"
set "BASE_SOURCES=solver\cleanroom\tari_c29_cleanroom.cpp solver\c29_solver.cu solver\walk_gpu.cu solver\p81\p81_trim.cu solver\p81\p81_seed.cu solver\p81\p81_recovery.cu solver\p81\p81_finder.cpp solver\p83\p83_rounds.cu solver\p84\p84_zarr.cu"
set "OBJS=bin\obj\tari_c29_cleanroom.obj bin\obj\c29_solver.obj bin\obj\walk_gpu.obj bin\obj\p81_trim.obj bin\obj\p81_seed.obj bin\obj\p81_recovery.obj bin\obj\p81_finder.obj bin\obj\p83_rounds.obj bin\obj\p84_zarr.obj bin\obj\c29_v3.obj bin\obj\p80_r0.obj bin\obj\p145_t1p.obj bin\obj\p74_engine.obj"
set "DEFAULT_ARCHS=%C29_FATBIN_ARCHS%"
if "%DEFAULT_ARCHS%"=="" set "DEFAULT_ARCHS=sm_86 sm_89 sm_120"

if not exist bin mkdir bin

set "MODE=%~1"
set "ARG2=%~2"

if "%MODE%"=="" (
    call :run_fatbin "%DEFAULT_ARCHS%"
    if errorlevel 1 exit /b 1
    for %%a in (%DEFAULT_ARCHS%) do (
        call :run_single "%%a"
        if errorlevel 1 exit /b 1
    )
    exit /b 0
)
if /i "%MODE%"=="fatbin" (
    if "%ARG2%"=="" (
        call :run_fatbin "%DEFAULT_ARCHS%"
    ) else (
        call :run_fatbin "%ARG2%"
    )
    exit /b !errorlevel!
)
if /i "%MODE%"=="all" (
    if "%ARG2%"=="" set "ARG2=%DEFAULT_ARCHS%"
    for %%a in (%ARG2%) do (
        call :run_single "%%a"
        if errorlevel 1 exit /b 1
    )
    exit /b 0
)
rem Single-arch build (classic path).
call :run_single "%MODE%"
exit /b %errorlevel%

:run_single
set "TARGET_ARCH=%~1"
set "TARGET_OUT=bin\c29_solver_%TARGET_ARCH%.exe"
set "TARGET_DESC=arch=%TARGET_ARCH%"
set "TARGET_FLAGS=-arch=%TARGET_ARCH%"
call :build_one
exit /b %errorlevel%

:run_fatbin
set "ALIST=%~1"
set "GFLAGS="
set "HIGHEST="
for %%a in (%ALIST%) do (
    set "A=%%a"
    set "C=!A:sm_=compute_!"
    set "GFLAGS=!GFLAGS! -gencode arch=!C!,code=!A!"
    set "HIGHEST=!A!"
)
set "C=!HIGHEST:sm_=compute_!"
set "GFLAGS=!GFLAGS! -gencode arch=!C!,code=!C!"
set "TARGET_ARCH="
set "TARGET_OUT=bin\c29_solver.exe"
set "TARGET_DESC=fatbin: %ALIST% + PTX@%HIGHEST%"
set "TARGET_FLAGS=%GFLAGS%"
call :build_one
if errorlevel 1 exit /b 1
echo arches embedded:
cuobjdump --list-elf "%TARGET_OUT%"
cuobjdump --list-ptx "%TARGET_OUT%"
exit /b 0

:build_one
set "BASE_EXTRA="
if not "%TARGET_ARCH%"=="" (
    if exist "solver\build_flags\%TARGET_ARCH%.flags" (
        for /f "usebackq tokens=1" %%L in (`findstr /b /c:"-D" "solver\build_flags\%TARGET_ARCH%.flags"`) do (
            set "BASE_EXTRA=!BASE_EXTRA! %%L"
        )
    )
)
if exist bin\obj rmdir /s /q bin\obj
mkdir bin\obj
echo building %TARGET_OUT% ^(%TARGET_DESC%^) ...
if not "%BASE_EXTRA%"=="" echo   base-TU defaults: %BASE_EXTRA%
for %%s in (%BASE_SOURCES%) do (
    echo   cc %%~nxs
    "%NVCC%" %CXXFLAGS% %BASE_EXTRA% %TARGET_FLAGS% -c "%%s" -o "bin\obj\%%~ns.obj"
    if errorlevel 1 exit /b 1
)
echo   cc c29_v3.cu (coupler unit, isolated codegen flags)
"%NVCC%" %CXXFLAGS% %COUPLER_FLAGS% -DC29_P140_SEED_DEFAULT=-1 %TARGET_FLAGS% -Isolver -c solver\c29_v3.cu -o bin\obj\c29_v3.obj
if errorlevel 1 exit /b 1
echo   cc p80_r0.cu (p80 clean-room coupler R0, isolated flags)
"%NVCC%" %CXXFLAGS% %COUPLER_FLAGS% %TARGET_FLAGS% -Isolver -c solver\p80\p80_r0.cu -o bin\obj\p80_r0.obj
if errorlevel 1 exit /b 1
echo   cc p145_t1p.cu (p145 T1', isolated flags)
"%NVCC%" %CXXFLAGS% %COUPLER_FLAGS% %TARGET_FLAGS% -Isolver -c solver\p145\p145_t1p.cu -o bin\obj\p145_t1p.obj
if errorlevel 1 exit /b 1
echo   cc p74_engine.cu (p74 clean-room trim, P74_NO_MAIN)
"%NVCC%" %CXXFLAGS% %TARGET_FLAGS% -Isolver -DP74_NO_MAIN -c solver\p74\p74_engine.cu -o bin\obj\p74_engine.obj
if errorlevel 1 exit /b 1
echo   link %TARGET_OUT%
"%NVCC%" %CXXFLAGS% %TARGET_FLAGS% %OBJS% -o "%TARGET_OUT%"
if errorlevel 1 exit /b 1
echo built: %TARGET_OUT%
exit /b 0
