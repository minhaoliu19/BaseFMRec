param(
    [string]$Python = '',
    [ValidateSet('ml-100k','amazon_beauty','steam','yelp')][string]$Dataset = 'ml-100k',
    [string]$Output = 'runs\full_score_fusion',
    [int[]]$Seeds = @(1997),
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [ValidateSet('torch','cpu')][string]$OptimizerBackend = 'torch',
    [int]$Threads = 8,
    [string]$BaselineConfig = 'configs\server_native128.json',
    [string]$FusionConfig = '',
    [switch]$CheckData,
    [switch]$CudaSafe,
    [switch]$EvaluateTest
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$fullPython = $Python
if (-not $fullPython) { $fullPython = Join-Path $PSScriptRoot '.venv-server\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $fullPython)) {
    $fullPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $fullPython)) { throw 'Pass -Python with an interpreter containing torch, numpy, scipy and timm'  }
& $fullPython -c "import torch, numpy, scipy, timm"
if ($LASTEXITCODE -ne 0) { throw 'Selected Python is missing model dependencies; pass -Python with a configured interpreter.' }
$arguments = @('-u','src/main.py','fusion','--dataset',$Dataset,'--output',$Output,
    '--baseline_config',$BaselineConfig,
    '--device',$Device,'--optimizer_backend',$OptimizerBackend,'--threads',[string]$Threads,'--seeds')
$arguments += @($Seeds | ForEach-Object { [string]$_ })
if ($FusionConfig) { $arguments += @('--fusion_config', $FusionConfig) }
if ($CudaSafe) { $arguments += '--cuda_safe' }
if ($CheckData) { $arguments += '--check_data' }
if ($EvaluateTest) { $arguments += '--evaluate_test' }
& $fullPython @arguments
if ($LASTEXITCODE -ne 0) { throw 'Full-data pipeline failed. Inspect pipeline_failure.json; no samples were skipped.' }
