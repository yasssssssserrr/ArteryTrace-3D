# Builds the container and runs both interfaces under Grand Challenge's limits. -Save also writes the upload archives.
param(
    [string]$InputRoot = (Join-Path $PSScriptRoot '..\topbrain-ta36\test\input'),
    # The CUDA 12.6 image supports the challenge's T4 but no RTX 50 card. Use cpu on such a machine.
    [ValidateSet('cuda', 'cpu')][string]$Device = 'cuda',
    [switch]$Save
)

$ErrorActionPreference = 'Stop'
$Tag = 'arterytrace-tb56'
$Repository = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Model = Join-Path $PSScriptRoot 'model'
$InputRoot = (Resolve-Path $InputRoot).Path

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw "docker $($args[0]) failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path (Join-Path $Model 'arterytrace-tb56\tb56\checkpoint.pth'))) {
    throw 'Model files are missing. Run prepare_model.py first.'
}

Invoke-Docker build --platform=linux/amd64 --tag $Tag --file (Join-Path $PSScriptRoot 'Dockerfile') $Repository

foreach ($Case in @(@('interf0', 'head-mr-angio'), @('interf1', 'head-ct-angio'))) {
    $InputPath = Join-Path $InputRoot $Case[0]
    $OutputPath = Join-Path $PSScriptRoot "test-output\$($Case[0])"
    New-Item -ItemType Directory -Force $OutputPath | Out-Null
    $Mask = Join-Path $OutputPath 'images\extended-head-angio-segmentation\output.mha'
    if (Test-Path $Mask) { Remove-Item $Mask }
    Invoke-Docker run --rm --platform=linux/amd64 --network=none --memory=31g --shm-size=8g --gpus=all --env TB56_DEVICE=$Device `
        --mount "type=bind,source=$InputPath,target=/input,readonly" `
        --mount "type=bind,source=$OutputPath,target=/output" `
        --mount "type=bind,source=$Model,target=/opt/ml/model,readonly" $Tag
    Invoke-Docker run --rm --network=none --entrypoint=python `
        --mount "type=bind,source=$InputPath,target=/input,readonly" `
        --mount "type=bind,source=$OutputPath,target=/output,readonly" `
        $Tag validate_output.py --input-dir "/input/images/$($Case[1])" `
        --output-file /output/images/extended-head-angio-segmentation/output.mha
}

if ($Save) {
    $Dist = New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot 'dist')
    $Tar = Join-Path $Dist "$Tag.tar"
    # Without :latest, docker save packs every tag of this image.
    Invoke-Docker save --output $Tar "${Tag}:latest"
    $Source = [IO.File]::OpenRead($Tar)
    $Target = [IO.File]::Create("$Tar.gz")
    $Gzip = New-Object IO.Compression.GZipStream($Target, [IO.Compression.CompressionLevel]::Optimal)
    try { $Source.CopyTo($Gzip) } finally { $Gzip.Dispose(); $Target.Dispose(); $Source.Dispose() }
    Remove-Item $Tar
    # Git's tar can shadow the Windows one and cannot open C: paths.
    & "$env:SystemRoot\System32\tar.exe" -czf (Join-Path $Dist "$Tag-model.tar.gz") -C $Model 'arterytrace-tb56'
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the model archive.' }
    Get-ChildItem $Dist | Select-Object Name, Length
}
