$ErrorActionPreference = 'Stop'

$DockerCommand = Get-Command docker.exe -ErrorAction SilentlyContinue
if ($DockerCommand) {
    $DockerPath = $DockerCommand.Source
} else {
    $DockerPath = Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\resources\bin\docker.exe'
    if (-not (Test-Path -LiteralPath $DockerPath)) {
        $DockerPath = Join-Path $env:ProgramFiles 'Docker\Docker\resources\bin\docker.exe'
    }
}
if (-not (Test-Path -LiteralPath $DockerPath)) {
    throw 'Docker CLI not found. Install or start Docker Desktop with the Linux engine.'
}
$env:PATH = "$(Split-Path -Parent $DockerPath);$env:PATH"

$ImageTag = 'arterytrace-ta36-resencm'
$ModelName = 'arterytrace-3d-resencm-ta36'
$ModelCheckpoint = Join-Path $PSScriptRoot "model\$ModelName\fold_0\checkpoint_latest.pth"
if (-not (Test-Path -LiteralPath $ModelCheckpoint)) {
    throw 'Model files are missing. Run the hf download command in README.md first.'
}

& (Join-Path $PSScriptRoot 'test_run.ps1')
if ($LASTEXITCODE -ne 0) {
    throw 'The local container smoke test failed; package creation stopped.'
}

$DistPath = Join-Path $PSScriptRoot 'dist'
New-Item -ItemType Directory -Force $DistPath | Out-Null
$ImageTar = Join-Path $DistPath 'arterytrace-ta36-resencm.tar'
$ImageArchive = Join-Path $DistPath 'arterytrace-ta36-resencm.tar.gz'
$ModelArchive = Join-Path $DistPath 'arterytrace-ta36-resencm-model.tar.gz'
$TarCommand = Get-Command tar.exe -ErrorAction SilentlyContinue
if (-not $TarCommand) {
    throw 'tar.exe is required to create the upload archives.'
}

& $DockerPath save --output $ImageTar $ImageTag
if ($LASTEXITCODE -ne 0) {
    throw 'Docker could not export the tested container image.'
}
& $TarCommand.Source -czf $ImageArchive -C $DistPath 'arterytrace-ta36-resencm.tar'
if ($LASTEXITCODE -ne 0) {
    throw 'Could not compress the container archive.'
}
Remove-Item -LiteralPath $ImageTar

& $TarCommand.Source -czf $ModelArchive -C (Join-Path $PSScriptRoot 'model') $ModelName
if ($LASTEXITCODE -ne 0) {
    throw 'Could not create the model archive.'
}

Get-Item $ImageArchive, $ModelArchive | Select-Object Name, Length
