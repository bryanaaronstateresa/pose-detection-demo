@echo off
REM One-click launcher for the WEB UI on Windows 11.
REM First run: creates the venv and installs everything.
REM After that: just activates and launches the browser app.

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

echo [run] starting web UI... a browser tab will open at http://127.0.0.1:5000
python app.py

pause
