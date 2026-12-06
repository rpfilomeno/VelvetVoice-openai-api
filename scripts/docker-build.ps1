<#
.SYNOPSIS
  Build the image, retrying until the download layer succeeds (flaky connections).

.DESCRIPTION
  uv downloads the CUDA wheels from PyPI without resuming a dropped file, so one TLS reset aborts
  the build. BuildKit keeps the uv cache mount between attempts, so each retry only fetches what is
  still missing. Combined with UV_CONCURRENT_DOWNLOADS=1 in the Dockerfile, a few attempts are
  usually enough.

.EXAMPLE
  ./scripts/docker-build.ps1
  ./scripts/docker-build.ps1 -Attempts 20
#>
param([int]$Attempts = 10)

$ErrorActionPreference = "Continue"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
        Write-Host "build attempt $attempt/$Attempts ..."
        docker compose build
        if ($LASTEXITCODE -eq 0) {
            Write-Host "image built: velvet-voice-openai-api:latest"
            exit 0
        }
        Write-Host "attempt $attempt failed; cached wheels are kept, retrying in 15 s"
        Start-Sleep -Seconds 15
    }
    throw "build did not succeed after $Attempts attempts"
}
finally {
    Pop-Location
}
