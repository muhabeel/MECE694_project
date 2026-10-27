# Download every dataset in datasets_link.yaml whose download flag is true.
# Each dataset's command runs from inside datasets/<dataset_name>. A dataset whose
# link is a Zenodo record needs no command: download_zenodo.py fetches and unzips it.
#
# Usage (from anywhere):  .\scripts\download_datasets.ps1

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Activate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
$ConfigFile = Join-Path $ProjectRoot "datasets_link.yaml"
$DatasetsDir = Join-Path $ProjectRoot "datasets"

if (-not (Test-Path $Activate)) {
    Write-Error "No virtual environment at .venv. Run 'uv sync' in the project root first."
}

# Work from the project root, and return the caller to where they started.
Push-Location $ProjectRoot
. $Activate
try {
    $Entries = python (Join-Path $PSScriptRoot "list_datasets.py") $ConfigFile
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Could not read $ConfigFile."
    }

    $Failed = @()
    foreach ($Line in $Entries) {
        $Name, $Download, $Command, $Link = $Line -split "`t", 4

        if ($Download -ne "true") {
            Write-Host "[skip] $Name (download: false)"
            continue
        }
        if ([string]::IsNullOrWhiteSpace($Command) -and $Link -match "zenodo\.org/records?/\d+") {
            $Command = "python `"$(Join-Path $PSScriptRoot 'download_zenodo.py')`" `"$Link`""
        }
        if ([string]::IsNullOrWhiteSpace($Command)) {
            Write-Warning "[skip] $Name has download: true but no command."
            continue
        }

        $Target = Join-Path $DatasetsDir $Name
        New-Item -ItemType Directory -Force -Path $Target | Out-Null

        Write-Host "[download] $Name -> datasets\$Name"
        Write-Host "           $Command"
        Push-Location $Target
        try {
            Invoke-Expression $Command
            if ($LASTEXITCODE -ne 0) { $Failed += $Name }
        }
        catch {
            Write-Warning $_
            $Failed += $Name
        }
        finally {
            Pop-Location
        }
    }

    if ($Failed.Count -gt 0) {
        Write-Error "These downloads failed: $($Failed -join ', ')"
    }
    Write-Host "All requested downloads finished."
}
finally {
    deactivate
    Pop-Location
}
