param(
    [string]$InputRoot = (Join-Path $PSScriptRoot 'test\input'),
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'auto'
)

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

$ModelPath = Join-Path $PSScriptRoot 'model'
$Checkpoint = Join-Path $ModelPath 'arterytrace-3d-resencm-ta36\fold_0\checkpoint_latest.pth'
if (-not (Test-Path -LiteralPath $Checkpoint)) {
    throw 'Model files are missing. Run the hf download command in README.md first.'
}

$ImageTag = 'arterytrace-ta36-resencm'
$OutputRoot = Join-Path $PSScriptRoot 'test\output'

function Invoke-Docker {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$DockerArgs)
    & $DockerPath @DockerArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Docker command failed with exit code $LASTEXITCODE"
    }
}

Invoke-Docker build --progress=plain --platform=linux/amd64 --tag $ImageTag $PSScriptRoot

foreach ($Case in @(
    @{ Interface = 'interf0'; Slug = 'head-mr-angio' },
    @{ Interface = 'interf1'; Slug = 'head-ct-angio' }
)) {
    $InputPath = Join-Path $InputRoot $Case.Interface
    $OutputPath = Join-Path $OutputRoot $Case.Interface
    $OutputFile = Join-Path $OutputPath 'images\extended-head-angio-segmentation\output.mha'
    New-Item -ItemType Directory -Force $OutputPath | Out-Null
    if (Test-Path -LiteralPath $OutputFile) {
        Remove-Item -LiteralPath $OutputFile
    }

    Write-Host "Running $($Case.Interface) ($($Case.Slug))"
    Invoke-Docker run --rm --platform=linux/amd64 --network=none --memory=31g --shm-size=8g --gpus=all `
        --env "TA36_INFERENCE_DEVICE=$Device" `
        --mount "type=bind,source=$InputPath,target=/input,readonly" `
        --mount "type=bind,source=$OutputPath,target=/output" `
        --mount "type=bind,source=$ModelPath,target=/opt/ml/model,readonly" `
        $ImageTag

    Invoke-Docker run --rm --network=none `
        --mount "type=bind,source=$InputPath,target=/input,readonly" `
        --mount "type=bind,source=$OutputPath,target=/output,readonly" `
        --entrypoint=python $ImageTag /opt/app/validate_output.py `
        --input-dir "/input/images/$($Case.Slug)" `
        --output-file /output/images/extended-head-angio-segmentation/output.mha
}

Write-Host 'Both CTA and MRA outputs passed geometry and label validation.'
