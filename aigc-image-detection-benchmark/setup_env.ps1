$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$py = "C:\Users\zzk13\AppData\Local\Programs\Python\Python313\python.exe"

if (-not (Test-Path "venv")) {
    & $py -m venv venv
}

$vpy = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
& $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
& $vpy -m pip install -r requirements.txt

Write-Output "==> 环境安装完成"
Write-Output "    下一步: .\venv\Scripts\python.exe download_models.py"
