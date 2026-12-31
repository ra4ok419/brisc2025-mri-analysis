# Overnight grid, priority order, resumable: finished runs (metrics.json present) are skipped, interrupted runs continue
# from last.pt, one failing run never stops the loop.  Start:  powershell -ExecutionPolicy Bypass -File src\run_overnight.ps1
# Log: outputs\runs\overnight_log.csv (run, stage, exit_code, duration_s, started); per-run stdout/stderr: outputs\runs\logs\
param([int]$Epochs = 30, [string]$Out = "outputs\runs", [string]$Data = "data_clean", [string[]]$Extra = @())
$ErrorActionPreference = "Continue"
$env:HF_HUB_DISABLE_XET = "1"
$env:PYTHONWARNINGS = "ignore"
$Extra = @($Extra | ForEach-Object { $_ -split "," })  # tolerate -File with a comma list
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "$Out\logs" | Out-Null
$log = "$Out\overnight_log.csv"
if (-not (Test-Path $log)) { "run,stage,exit_code,duration_s,started" | Out-File $log -Encoding ascii }

function Invoke-Step($name, $stage, $pyargs) {
    $t0 = Get-Date
    $p = Start-Process -FilePath $py -ArgumentList $pyargs -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$Out\logs\${name}_$stage.out.log" -RedirectStandardError "$Out\logs\${name}_$stage.err.log"
    $dur = [int]((Get-Date) - $t0).TotalSeconds
    "$name,$stage,$($p.ExitCode),$dur,$($t0.ToString('s'))" | Out-File $log -Append -Encoding ascii
    return $p.ExitCode
}

function Invoke-Run($model, $tag, $trainArgs, $seed) {
    $name = "${model}_${tag}_${seed}"
    $dir = "$Out\$name"
    if (-not (Test-Path "$dir\metrics.json")) {
        $a = @("src\train.py", "--model", $model, "--seed", $seed, "--epochs", $Epochs, "--out", $Out, "--data", $Data, "--resume") + $Extra + $trainArgs
        [void](Invoke-Step $name "train" $a)
    }
    if ((Test-Path "$dir\metrics.json") -and -not (Test-Path "$dir\metrics_maskbrain.json")) {
        [void](Invoke-Step $name "maskbrain" @("src\evaluate.py", "--run", $dir, "--data", $Data, "--mask-brain"))
    }
}

function Invoke-Lopo($seed) {  # held-out plane -> train planes
    foreach ($held in "axial", "coronal", "sagittal") {
        $train = @("axial", "coronal", "sagittal") | Where-Object { $_ -ne $held }
        foreach ($m in "A", "B", "C") { Invoke-Run $m "lopo-$held" (@("--planes") + $train) $seed }
    }
}
function Invoke-Folds($folds, $seed) {
    foreach ($f in $folds) { foreach ($m in "A", "B", "C") { Invoke-Run $m "f$f" @("--fold", $f) $seed } }
}

# weights are cached once, so no run fails on the network
[void](Invoke-Step "prefetch" "weights" @("src\prefetch_weights.py"))

Invoke-Lopo 0            # (1) leave-one-plane-out, seed 0
Invoke-Folds @(0) 0      # (2) K-fold fold 0, seed 0
Invoke-Lopo 1            # (3) LOPO seed 1
Invoke-Folds @(1,2,3,4) 0  # (4) K-fold folds 1-4, seed 0
Invoke-Lopo 2            # (5) LOPO seed 2
"ALL DONE $(Get-Date -Format s)" | Out-File $log -Append -Encoding ascii
