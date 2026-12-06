<#
.SYNOPSIS
  Resumable wheel download for flaky connections.

.DESCRIPTION
  Re-runs curl --continue-at until the file matches the remote size. Stalled transfers are
  aborted after 60 s below 2 KB/s so the loop retries instead of hanging, and a dropped
  connection only costs the bytes not yet on disk.

.EXAMPLE
  ./scripts/get-wheel.ps1 -Url "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl" -ExpectedSha256 7c78215c3af4f62e63f2b2e360f1722fc719b0853c7ac22666483d9810613a4c
  uv pip install wheels/torch-2.11.0+cu128-cp312-cp312-win_amd64.whl
  uv sync --offline
#>
param(
    [Parameter(Mandatory = $true)][string]$Url,
    [string]$OutDir = "",
    [string]$ExpectedSha256,
    [int]$Retries = 100
)

$ErrorActionPreference = "Stop"
if (-not $OutDir) {
    # $PSScriptRoot is not set in param defaults under `powershell -File`.
    $root = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
    $OutDir = Join-Path $root "..\wheels"
}
$name = [uri]::UnescapeDataString(($Url -split "/")[-1])
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$target = Join-Path $OutDir $name

$head = curl.exe -sIL --max-time 30 $Url
$length = ($head | Select-String -Pattern '^content-length:\s*(\d+)' | Select-Object -Last 1).Matches.Groups[1].Value
if (-not $length) { throw "No content-length for $Url" }
$length = [long]$length

for ($attempt = 1; $attempt -le $Retries; $attempt++) {
    $have = if (Test-Path $target) { (Get-Item $target).Length } else { 0 }
    if ($have -eq $length) { break }
    if ($have -gt $length) { Remove-Item $target; $have = 0 }
    Write-Host ("attempt {0}: {1:N1}/{2:N1} MB" -f $attempt, ($have / 1MB), ($length / 1MB))

    if ($have -gt 0) {
        curl.exe -sSL --fail -C - --connect-timeout 20 --speed-limit 2048 --speed-time 60 `
            --retry 2 --retry-delay 2 --retry-all-errors -o $target $Url
        if ($LASTEXITCODE -eq 33) { Remove-Item $target -ErrorAction SilentlyContinue }  # no range support
    }
    else {
        curl.exe -sSL --fail --connect-timeout 20 --speed-limit 2048 --speed-time 60 `
            --retry 2 --retry-delay 2 --retry-all-errors -o $target $Url
    }
}

$final = if (Test-Path $target) { (Get-Item $target).Length } else { 0 }
if ($final -ne $length) { throw "Incomplete after $Retries attempts: $final / $length bytes" }

if ($ExpectedSha256) {
    $actual = (Get-FileHash -Algorithm SHA256 $target).Hash.ToLower()
    if ($actual -ne $ExpectedSha256.ToLower()) {
        throw "SHA256 mismatch: got $actual"
    }
    Write-Host "sha256 ok"
}

Write-Host "downloaded $target"
