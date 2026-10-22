@echo off
rem Train the tunnel lamp detector and run it on the tunnel test images (Windows, NVIDIA GPU).
rem Works from the repository (notebooks\gpu\) or from a copied folder holding this file, tunnel_lamps.py and data\.
rem First run installs PyTorch (CUDA 12.8, needed for RTX 50 series) and RF-DETR into .venv-gpu: about 3 GB.
setlocal
set HERE=%~dp0
set SCRIPT=%HERE%tunnel_lamps.py
if exist "%HERE%data\raw\lamps" (cd /d "%HERE%") else (cd /d "%HERE%..\..")
set UV_HTTP_TIMEOUT=900

rem uv from its installer is on PATH; uv from "pip install uv" may only be reachable as "python -m uv".
set UV=uv
where uv >nul 2>nul
if errorlevel 1 (
  python -m uv --version >nul 2>nul
  if errorlevel 1 (
    echo uv is not installed. Either run "pip install uv", or in PowerShell:
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo then open a new terminal and run this file again.
    exit /b 1
  )
  set UV=python -m uv
)
if not exist "data\raw\lamps\openimages\coco\train\_annotations.coco.json" (
  echo Training data not found at %CD%\data\raw\lamps\openimages\coco
  exit /b 1
)

if not exist .venv-gpu\Scripts\python.exe (
  echo [1/4] Installing PyTorch and RF-DETR ...
  %UV% venv .venv-gpu --python 3.11 || exit /b 1
  %UV% pip install --python .venv-gpu\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
  %UV% pip install --python .venv-gpu\Scripts\python.exe "rfdetr[train]==1.11.2" || exit /b 1
)

echo [2/4] Checking the GPU ...
.venv-gpu\Scripts\python.exe -c "import sys, torch; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found'); sys.exit(0 if ok else 1)"
if errorlevel 1 (
  echo No CUDA GPU visible to PyTorch. Update the NVIDIA driver, check nvidia-smi works, and run again.
  exit /b 1
)

echo [3/4] Training (about an hour) ...
.venv-gpu\Scripts\python.exe "%SCRIPT%" train || exit /b 1

echo [4/4] Detecting lamps on the tunnel images ...
.venv-gpu\Scripts\python.exe "%SCRIPT%" detect || exit /b 1

echo.
echo Done. Bring back these two files:
echo   %CD%\data\raw\lamps\tunnels\detections_rfdetr.jsonl
echo   %CD%\data\weights\lamps\checkpoint_best_total.pth
