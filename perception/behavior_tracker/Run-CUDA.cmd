@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0..\.." || exit /b 1
if not exist ".venv-behavior-cuda\Scripts\python.exe" (
    echo Set up the CUDA environment described in perception\behavior_tracker\README.md.
    popd
    exit /b 1
)
call "offline\runtime-path.cmd"
if exist ".venv-behavior-cuda\cuda-runtime\cudnn64_9.dll" (
    set "SMARTDMS_CUDA_DLL_DIR=%CD%\.venv-behavior-cuda\cuda-runtime"
    set "PATH=%CD%\.venv-behavior-cuda\cuda-runtime;%PATH%"
)
if "%~1"=="" (
    ".venv-behavior-cuda\Scripts\python.exe" -m perception.behavior_tracker.demo 0 --with-head --mode debug --stride 2 --onnx-device cuda
) else (
    ".venv-behavior-cuda\Scripts\python.exe" -m perception.behavior_tracker.demo %* --onnx-device cuda
)
set "SMARTDMS_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %SMARTDMS_EXIT_CODE%
