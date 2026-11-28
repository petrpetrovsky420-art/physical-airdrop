# Physical AirDrop: one-command start (Windows PowerShell).
#   .\start.ps1            install deps (first run), build frontend, start HTTPS server on :8443
#   .\start.ps1 -NoML      skip torch/transformers (demo mode + heuristic depth only)
#   .\start.ps1 -Dev       also run the Vite dev server with hot reload on :5173
#   .\start.ps1 -Http      plain HTTP (USB only: Chrome treats http://localhost via adb reverse as secure)
# If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\start.ps1
param([switch]$NoML, [switch]$Dev, [switch]$Http, [int]$Port = 8443)
$Scheme = if ($Http) { 'http' } else { 'https' }
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$Root = (Get-Location).Path
function Say($m) { Write-Host "==> $m" -ForegroundColor Green }
function Warn($m) { Write-Host "!! $m" -ForegroundColor Yellow }

# --- Python backend
$py = $null
foreach ($c in @('py -3.12', 'py -3.11', 'py -3.10', 'python')) {
  $exe, $arg = $c.Split(' ', 2)
  if (Get-Command $exe -ErrorAction SilentlyContinue) {
    & $exe $arg -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) { $py = $c; break }
  }
}
if (-not $py) { throw 'Python 3.10+ is required (https://www.python.org/downloads/)' }

$venv = Join-Path $Root 'backend\.venv'
$vpy = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $vpy)) {
  Say "Creating Python virtualenv"
  $exe, $arg = $py.Split(' ', 2)
  & $exe $arg -m venv $venv
  & $vpy -m pip install -q --upgrade pip
}

function Install-Req($req, $extra = @()) {
  $stamp = Join-Path $venv ('.' + (Split-Path $req -Leaf) + '.stamp')
  if (-not (Test-Path $stamp) -or ((Get-FileHash $req).Hash -ne (Get-FileHash $stamp).Hash)) {
    Say "Installing $(Split-Path $req -Leaf)"
    & $vpy -m pip install -r $req @extra
    if ($LASTEXITCODE -ne 0) { throw "pip install failed for $req" }
    Copy-Item $req $stamp
  }
}
Install-Req 'backend\requirements.txt'
if (-not $NoML) {
  try {
    # PyPI torch on Windows is CPU-only: use the CUDA wheel index when an NVIDIA GPU is present.
    if ((Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and -not (Test-Path (Join-Path $venv '.torch-cuda'))) {
      Say 'NVIDIA GPU found: installing CUDA build of torch'
      & $vpy -m pip install torch --index-url https://download.pytorch.org/whl/cu124
      if ($LASTEXITCODE -eq 0) { New-Item (Join-Path $venv '.torch-cuda') -ItemType File | Out-Null }
    }
    Install-Req 'backend\requirements-ml.txt'
  } catch { Warn "ML dependencies failed to install; photo/video will use heuristic depth. $_" }
}
Push-Location backend
& $vpy -c "from app.device import detect_device as d; i=d(); print(f'    compute device: {i.device} ({i.name}), torch={i.torch_version}')"
Pop-Location

# --- Certificates
Say 'Checking HTTPS certificates'
& $vpy backend\scripts\gen_certs.py

# --- Frontend
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw 'Node.js 18+ (npm) is required: https://nodejs.org' }
if (-not (Test-Path 'frontend\node_modules')) { Say 'Installing frontend dependencies'; Push-Location frontend; npm install --no-fund --no-audit; Pop-Location }
Say 'Building frontend'
Push-Location frontend; npm run build --silent; if ($LASTEXITCODE -ne 0) { throw 'frontend build failed' }; Pop-Location

# --- Android over USB
if (Get-Command adb -ErrorAction SilentlyContinue) {
  try { adb get-state 2>&1 | Out-Null } catch { }
  if ($LASTEXITCODE -eq 0) { adb reverse "tcp:$Port" "tcp:$Port" | Out-Null; Say "adb reverse tcp:$Port -> phone can open ${Scheme}://localhost:$Port" }
}

Write-Host ''
Say 'Open on your phone:'
Write-Host "    Android over USB (adb reverse):  ${Scheme}://localhost:$Port   <- recommended"
if (-not $Http) {
  $ips = (Get-Content certs\server.json | ConvertFrom-Json).ips | Where-Object { $_ -ne '127.0.0.1' }
  foreach ($ip in $ips) { Write-Host "    Android over Wi-Fi (same LAN):   https://${ip}:$Port" }
}
if (-not $Http) { Write-Host '    (Self-signed certificate: in Chrome tap Advanced -> Proceed once.)' }
if (-not (Get-Command adb -ErrorAction SilentlyContinue)) { Warn 'adb not found: install Android platform-tools for USB (see README)' }
Write-Host '    (Allow Python through Windows Firewall on Private networks when prompted.)'
Write-Host ''

if ($Dev) { Start-Process -NoNewWindow -WorkingDirectory frontend npx -ArgumentList 'vite', '--host' }
Set-Location backend
if ($Http) { & $vpy -m uvicorn app.main:app --host 127.0.0.1 --port $Port }
else { & $vpy -m uvicorn app.main:app --host 0.0.0.0 --port $Port --ssl-keyfile "$Root\certs\server.key" --ssl-certfile "$Root\certs\server.crt" }
