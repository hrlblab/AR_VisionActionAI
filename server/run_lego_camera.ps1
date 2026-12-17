param([string]$Config = (Join-Path $PSScriptRoot 'lego_camera_protocols.json'))
$ErrorActionPreference = 'Stop'
$workers = @()
$oldConfig = $env:LEGO_CAMERA_CONFIG
$oldSam = $env:LEGO_SAM_URL
$oldThreads = $env:OMP_NUM_THREADS
$oldMkl = $env:MKL_NUM_THREADS
try {
    $Config = (Resolve-Path -LiteralPath $Config).Path
    foreach ($port in @(8012,8013)) {
        $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$port)
        try { $listener.Start() } finally { $listener.Stop() }
    }
    $logs = Join-Path $PSScriptRoot ('local_data/unity_camera_runs/' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    New-Item -ItemType Directory -Path $logs -ErrorAction Stop | Out-Null
    $env:LEGO_CAMERA_CONFIG = $Config
    $env:LEGO_SAM_URL = 'http://127.0.0.1:8012'
    $env:OMP_NUM_THREADS = '4'; $env:MKL_NUM_THREADS = '4'
    $workers += Start-Process -WindowStyle Hidden -PassThru -FilePath (Join-Path $PSScriptRoot '.venv-sam3/Scripts/python.exe') `
        -ArgumentList @('sam3_worker.py','--port','8012','--threshold','0.35','--retain-cuda-cache') -WorkingDirectory $PSScriptRoot `
        -RedirectStandardOutput (Join-Path $logs 'sam.stdout.log') -RedirectStandardError (Join-Path $logs 'sam.stderr.log')
    $workers += Start-Process -WindowStyle Hidden -PassThru -FilePath (Join-Path $PSScriptRoot '.venv/Scripts/python.exe') `
        -ArgumentList @('-m','uvicorn','lego_camera_server:production_app','--factory','--host','127.0.0.1','--port','8013') -WorkingDirectory $PSScriptRoot `
        -RedirectStandardOutput (Join-Path $logs 'api.stdout.log') -RedirectStandardError (Join-Path $logs 'api.stderr.log')
    Write-Output "VisionLanguageProtocol camera services starting. Logs: $logs"
    Write-Output 'Unity: VisionLanguageProtocol > Online Camera > Open Camera Scene. Press Play, then Start guidance.'
    Write-Output 'Ctrl+C stops only the two services launched here. Webcam images are not saved unless a one-frame diagnostic capture is explicitly armed.'
    while ($true) {
        if (Test-Path -LiteralPath (Join-Path $logs 'stop')) { break }
        if ($workers | Where-Object HasExited) { throw "A service exited; inspect $logs" }
        Start-Sleep -Seconds 2
    }
}
finally {
    foreach ($worker in $workers) { if (-not $worker.HasExited) { $worker.Kill(); $worker.WaitForExit() } }
    $env:LEGO_CAMERA_CONFIG = $oldConfig; $env:LEGO_SAM_URL = $oldSam
    $env:OMP_NUM_THREADS = $oldThreads; $env:MKL_NUM_THREADS = $oldMkl
}
