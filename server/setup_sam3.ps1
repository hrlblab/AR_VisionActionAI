param([string]$Python = "python")
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $env:UV_CACHE_DIR = Join-Path $PSScriptRoot 'local_data\uv-cache'
    if (-not (Test-Path '.venv-sam3\Scripts\python.exe')) {
        & uv venv --python $Python .venv-sam3
        if ($LASTEXITCODE -ne 0) { throw 'SAM 3 environment creation failed' }
    }
    & uv pip install --python .venv-sam3\Scripts\python.exe 'torch==2.10.0' 'torchvision==0.25.0' --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch install failed' }
    & uv pip install --python .venv-sam3\Scripts\python.exe -r requirements-sam3.txt
    if ($LASTEXITCODE -ne 0) { throw 'SAM 3 dependencies install failed' }
    & .\.venv-sam3\Scripts\python.exe -c "import torch; from transformers import Sam3Model, Sam3Processor; print('SAM3 imports OK; CUDA available:', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw 'SAM 3 import check failed' }
    Write-Host 'Environment ready. Model weights require separate approved facebook/sam3 access.'
} finally {
    Pop-Location
}
