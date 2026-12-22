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

# Ports that Chrome, Edge and Firefox refuse to open (ERR_UNSAFE_PORT), per the Fetch spec.
$UnsafePorts = @(1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95, 101, 102, 103, 104,
    109, 110, 111, 113, 115, 117, 119, 123, 135, 137, 139, 143, 161, 179, 389, 427, 465, 512, 513, 514, 515, 526, 530, 531,
    532, 540, 548, 554, 556, 563, 587, 601, 636, 989, 990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061,
    6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080)

# Returns $true if the port is usable; prints the reason and returns $false if not.
function Test-PortUsable([string]$Port) {
    $n = 0
    if (-not [int]::TryParse($Port, [ref]$n) -or $n -lt 1 -or $n -gt 65535) {
        Write-Host "  '$Port' is not a valid port (1-65535)."; return $false
    }
    if ($UnsafePorts -contains $n) {
        Write-Host "  Port $n is blocked by web browsers (ERR_UNSAFE_PORT). Choose another, e.g. 8080."; return $false
    }
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        if ($client.ConnectAsync('127.0.0.1', $n).Wait(500)) {
            Write-Host "  Port $n is already in use on this machine. Choose another."; return $false
        }
    } catch { } finally { $client.Dispose() }
    return $true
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
    do {
        $port = Read-Host 'Port [8000]'; if (-not $port) { $port = '8000' }
    } until (Test-PortUsable $port)
    $content = @(
        'COMPOSE_PATH_SEPARATOR=:'
        "COMPOSE_FILE=$composeFile"
        "YOSINT_PORT=$port"
        'YOSINT_DEVICE=auto'
        "DJANGO_SECRET_KEY=$(New-Secret)"
        "YOSINT_FIELD_KEY=$(New-Secret)"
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
