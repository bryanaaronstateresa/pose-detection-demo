@echo off
REM One-click launcher for Windows 11.
REM First run: creates the venv and installs everything.
REM After that: just activates and runs.
REM
REM Usage:  run.bat            (webcam)
REM         run.bat sample.mp4 (a video file)

cd /d "%~dp0"

if not exist "venv\" (
    echo [setup] creating virtual environment...
    py -m venv venv
    call venv\Scripts\activate.bat
    echo [setup] installing PyTorch ^(CUDA 12.8 build^)...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    echo [setup] installing remaining requirements...
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate.bat
)

echo [check] verifying GPU...
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '-', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"

echo [run] starting detector...
python detect.py %1

pause
