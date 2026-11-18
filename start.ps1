$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$yuyiPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $yuyiPython)) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw '创建虚拟环境失败。' }
}
& $yuyiPython -c "import importlib.util,sys; sys.exit(0 if all(importlib.util.find_spec(p) is not None for p in ['fastapi','uvicorn','httpx']) else 1)"
if ($LASTEXITCODE -ne 0) {
    & $yuyiPython -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw '依赖安装失败，请查看上方输出。' }
}
Write-Host '余忆正在启动，健康检查成功后会打开浏览器；按 Ctrl+C 停止。'
& $yuyiPython -u run.py --open
if ($LASTEXITCODE -ne 0) { throw '余忆未成功启动，详细错误请查看 data\logs\startup.log。' }

