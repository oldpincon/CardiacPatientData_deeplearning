# run_mlp.ps1 — 每折開一個新的 Python 程序跑 MLP_nested_cv.py（--one-fold），直到該分析全部完成
# TensorFlow 在 Windows 上會隨模型數量累積記憶體；每折重開程序可讓記憶體維持在約 1.5 GB。
# 每折結果存在 results/ckpt_<tag>/，中斷後重跑本腳本會從未完成的折接續。結果與一次跑完相同。
#
# 用法（在本資料夾執行）：
#   powershell -ExecutionPolicy Bypass -File run_mlp.ps1 -Version v2 -Analysis primary
#   powershell -ExecutionPolicy Bypass -File run_mlp.ps1 -Version v2 -Analysis primary -FirstRepeat 4
# 輸出：results/log_mlp_<version>_<analysis>.txt（附加寫入）與一般結果檔

param(
    [string]$Version = "v1",
    [Parameter(Mandatory = $true)][ValidateSet("primary", "no_labs", "min10")][string]$Analysis,
    [int]$FirstRepeat = 1,
    [string]$Python = "",                       # 預設：主研究 repo 的 .venv
    [string]$ResultsDir = "results",            # 測試時可指到暫存資料夾
    [switch]$Quick                              # 只測試腳本流程（結果不可用）
)

$ErrorActionPreference = "Stop"
# PowerShell 5.1 的參數預設值拿不到 $PSScriptRoot，所以在這裡設定
if (-not $Python) { $Python = Join-Path $PSScriptRoot "..\CardiacPatientData_LSTM\.venv\Scripts\python.exe" }
$Python = (Resolve-Path $Python).Path      # 轉成絕對路徑，找不到就直接報錯
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:TF_CPP_MIN_LOG_LEVEL = "3"
Set-Location $PSScriptRoot
$suffix = if ($FirstRepeat -ne 1) { "_r$FirstRepeat" } else { "" }
New-Item -ItemType Directory -Force $ResultsDir | Out-Null
$ResultsDir = (Resolve-Path $ResultsDir).Path
$log = Join-Path $ResultsDir "log_mlp_${Version}_${Analysis}${suffix}$(if ($Quick) { '_quick' }).txt"
$extra = if ($Quick) { "--quick" } else { "" }

function Write-Log($msg) { Write-Host $msg; Add-Content -Path $log -Value $msg -Encoding UTF8 }

while ($true) {
    # 交給 cmd 重新導向：log 保持 UTF-8（PowerShell 5.1 的 >> 會寫成 UTF-16）
    # 外層多一對引號：cmd /c 會去掉整串最外面的一對引號
    cmd /c "`"`"$Python`" MLP_nested_cv.py --version $Version --analysis $Analysis --first-repeat $FirstRepeat --one-fold --results-dir `"$ResultsDir`" $extra >> `"$log`" 2>&1`""
    $code = $LASTEXITCODE
    if ($code -eq 3) { continue }              # 完成一折，還有未完成的折
    if ($code -eq 0) { Write-Log "完成：$Version $Analysis"; exit 0 }
    Write-Log "錯誤：exit code $code，停止（已完成的折保留在 ckpt，可重跑接續）"
    exit $code
}
