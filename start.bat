@echo off
setlocal EnableExtensions EnableDelayedExpansion
title Multimodal Indoor Reconstruction

set "ROOT=%~dp0"
set "PYTHON=%ROOT%.venv\Scripts\python.exe"
set "INPUT=%ROOT%input"
set "OUTPUT=%ROOT%output"
set "CAMERA=%ROOT%configs\redmi_k70.json"
set "COLMAP=D:\xuexi\colmap\colmap-x64-windows-cuda\COLMAP.bat"
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "CUDA_HOME=D:\ORB_SLAM3_Data\CUDA\v13.2"
set "CUDA_PATH=%CUDA_HOME%"
set "TORCH_CUDA_ARCH_LIST=8.9"
set "MAX_JOBS=2"
set "FAST_COMPILE=1"
set "VERBOSE=1"

if not exist "%VCVARS%" (
    echo ERROR: Visual Studio compiler environment not found.
    goto :failed
)

call "%VCVARS%" >nul
if errorlevel 1 (
    echo ERROR: Failed to initialize Visual Studio environment.
    goto :failed
)

set "PATH=%ROOT%.venv\Scripts;%CUDA_HOME%\bin;%PATH%"

echo.
echo ==========================================
echo   Multimodal Indoor Reconstruction
echo ==========================================
echo.

if not exist "%PYTHON%" (
    echo ERROR: Python environment not found.
    goto :failed
)

if not exist "%CAMERA%" (
    echo ERROR: Camera configuration not found.
    goto :failed
)

if not exist "%COLMAP%" (
    echo ERROR: COLMAP not found.
    goto :failed
)
echo Checking gsplat CUDA extension...
"%PYTHON%" -c "from gsplat.cuda._backend import _C; print('gsplat CUDA extension ready.')"
if errorlevel 1 (
    echo ERROR: gsplat CUDA extension unavailable.
    goto :failed
)

if not exist "%INPUT%" mkdir "%INPUT%"
if not exist "%OUTPUT%" mkdir "%OUTPUT%"

set /a COUNT=0

for %%F in ("%INPUT%\*.mp4") do (
    if exist "%%~fF" (
        set /a COUNT+=1
        set "VIDEO=%%~fF"
        set "VIDEO_NAME=%%~nF"
    )
)

if not "!COUNT!"=="1" (
    echo ERROR: Exactly one MP4 file is required in input.
    echo Current MP4 count: !COUNT!
    goto :failed
)

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"

set "RUN_DIR=%OUTPUT%\!VIDEO_NAME!_!STAMP!"

if exist "!RUN_DIR!" (
    echo ERROR: Run directory already exists.
    goto :failed
)

mkdir "!RUN_DIR!"
if errorlevel 1 goto :failed

echo Input video: !VIDEO!
echo Output: !RUN_DIR!
echo.

echo [1/3] Running COLMAP reconstruction...
"%PYTHON%" -u "%ROOT%pipeline\reconstruct.py" ^
    --video "!VIDEO!" ^
    --camera "%CAMERA%" ^
    --output "!RUN_DIR!\reconstruction" ^
    --colmap "%COLMAP%"

if errorlevel 1 (
    echo ERROR: COLMAP reconstruction failed.
    goto :failed
)

if not exist "!RUN_DIR!\reconstruction\dense\sparse\points3D.bin" (
    echo ERROR: Dense COLMAP model is incomplete.
    goto :failed
)

if not exist "!RUN_DIR!\reconstruction\dense\images" (
    echo ERROR: Undistorted images not found.
    goto :failed
)

echo.
echo [2/3] Training 3D Gaussian Splatting...

"%PYTHON%" -u "%ROOT%pipeline\train_3dgs.py" ^
    --image-dir "!RUN_DIR!\reconstruction\dense\images" ^
    --model-dir "!RUN_DIR!\reconstruction\dense\sparse" ^
    --output-dir "!RUN_DIR!\training" ^
    --iterations 15000 ^
    --image-scale 0.5 ^
    --sh-degree 3

if errorlevel 1 (
    echo ERROR: 3DGS training failed.
    goto :failed
)

if not exist "!RUN_DIR!\training\checkpoint_15000.pt" (
    echo ERROR: Training checkpoint not found.
    goto :failed
)

echo.
echo [3/3] Exporting 3DGS PLY...

"%PYTHON%" -u "%ROOT%pipeline\export_ply.py" ^
    --checkpoint "!RUN_DIR!\training\checkpoint_15000.pt" ^
    --output "!RUN_DIR!\scene_15000.ply"

if errorlevel 1 (
    echo ERROR: PLY export failed.
    goto :failed
)

if not exist "!RUN_DIR!\scene_15000.ply" (
    echo ERROR: Exported PLY not found.
    goto :failed
)

echo.
echo ==========================================
echo   PIPELINE COMPLETED SUCCESSFULLY
echo ==========================================
echo.
echo Result directory:
echo !RUN_DIR!
echo.
echo Gaussian PLY:
echo !RUN_DIR!\scene_15000.ply
echo.
echo COLMAP dense point cloud:
echo !RUN_DIR!\reconstruction\dense\fused.ply
echo.
pause
exit /b 0

:failed
echo.
echo ==========================================
echo   PIPELINE FAILED
echo ==========================================
echo Existing files have been preserved.
echo Check reconstruction.log if available.
echo.
pause
exit /b 1
