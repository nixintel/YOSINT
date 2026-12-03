# YOSINT one-time setup for Windows: choose CPU or GPU, generate .env, build and start.
# Usage: .\setup.ps1            (interactive)
#        .\setup.ps1 -Device cpu|gpu [-NoStart]
param(
    [ValidateSet('cpu', 'gpu', '')][string]$Device = '',
    [switch]$NoStart
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function New-Secret([int]$Bytes = 32) {
    $b = New-Object byte[] $Bytes
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
    -join ($b | ForEach-Object { $_.ToString('x2') })
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker is not installed.' }
docker compose version | Out-Null

$hasGpu = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    try { nvidia-smi -L | Out-Host; $hasGpu = $true } catch { }
}
if (-not $hasGpu) { Write-Host 'No NVIDIA GPU detected (this is normal on most VMs).' }

if (-not $Device) {
    $default = if ($hasGpu) { '2' } else { '1' }
    Write-Host ''
    Write-Host 'How should YOSINT run inference?'
    Write-Host '  1) CPU  - works everywhere, smaller download (recommended for VMs)'
    Write-Host '  2) GPU  - NVIDIA only; needs GPU support in Docker Desktop / WSL2'
    $ans = Read-Host "Choose [$default]"
    if (-not $ans) { $ans = $default }
    switch ($ans) { '1' { $Device = 'cpu' } '2' { $Device = 'gpu' } default { throw 'Invalid choice' } }
}

$composeFile = if ($Device -eq 'gpu') { 'docker-compose.yml:docker-compose.gpu.yml' } else { 'docker-compose.yml' }
if ($Device -eq 'gpu' -and -not $hasGpu) { Write-Warning 'GPU build chosen but nvidia-smi was not found. The worker will fall back to CPU.' }

$envPath = Join-Path $PSScriptRoot '.env'
if (Test-Path $envPath) {
    Write-Host "Existing .env found: keeping secrets, switching build to $Device."
    $lines = Get-Content $envPath | Where-Object { $_ -notmatch '^COMPOSE_FILE=' -and $_ -notmatch '^COMPOSE_PATH_SEPARATOR=' }
    $lines = @('COMPOSE_PATH_SEPARATOR=:', "COMPOSE_FILE=$composeFile") + $lines
    [System.IO.File]::WriteAllLines($envPath, $lines)
} else {
    $adminUser = Read-Host 'Admin username [admin]'; if (-not $adminUser) { $adminUser = 'admin' }
    $adminEmail = Read-Host 'Admin email [admin@example.com]'; if (-not $adminEmail) { $adminEmail = 'admin@example.com' }
    $sec = Read-Host 'Admin password (blank = generate)' -AsSecureString
    $adminPw = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
    $generated = $false
    if (-not $adminPw) { $adminPw = (New-Secret 8); $generated = $true }
    $port = Read-Host 'Port [8000]'; if (-not $port) { $port = '8000' }
    $content = @(
        'COMPOSE_PATH_SEPARATOR=:'
        "COMPOSE_FILE=$composeFile"
        "YOSINT_PORT=$port"
        'YOSINT_DEVICE=auto'
        "DJANGO_SECRET_KEY=$(New-Secret)"
        'DJANGO_DEBUG=0'
        'DJANGO_ALLOWED_HOSTS=*'
        "DJANGO_CSRF_TRUSTED_ORIGINS=http://localhost:$port,http://127.0.0.1:$port"
        'POSTGRES_DB=yosint'
        'POSTGRES_USER=yosint'
        "POSTGRES_PASSWORD=$(New-Secret)"
        'POSTGRES_HOST=db'
        'REDIS_URL=redis://redis:6379/0'
        "YOSINT_ADMIN_USER=$adminUser"
        "YOSINT_ADMIN_EMAIL=$adminEmail"
        "YOSINT_ADMIN_PASSWORD=$adminPw"
    )
    [System.IO.File]::WriteAllLines($envPath, $content)
    if ($generated) { Write-Host "Generated admin password: $adminPw  (also stored in .env)" }
}

Write-Host "Building ($Device). The first build downloads PyTorch and YOLO weights; this can take a while..."
docker compose build
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
if (-not $NoStart) {
    docker compose up -d
    $port = ((Get-Content $envPath | Where-Object { $_ -match '^YOSINT_PORT=' }) -split '=')[1]
    Write-Host ''
    Write-Host "YOSINT is starting at http://localhost:$port"
    Write-Host 'Check the System status page to confirm the worker device.'
}
