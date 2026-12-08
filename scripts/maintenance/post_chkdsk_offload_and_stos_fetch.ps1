<#
.SYNOPSIS
    Post-chkdsk D: dirty-bit gate, SHA-256-verified C:->D: offload (15.23 GiB), and MIT scrollprize/stos fetch.

.DESCRIPTION
    Idempotent maintenance utility for vesuvius-lab:
      Step 1 (Hard Dirty-Bit Gate): Queries `fsutil dirty query D:` and fails closed (exit 2)
          unless volume D: explicitly reports `NOT Dirty` (and does not match `\bis Dirty\b`).
      Step 2 (Free Space + FAT32 <4 GiB Guard): Requires >= 25 GiB free on D: and checks every
          staged file against the 4,000,000,000-byte FAT32 guard, splitting any oversized file via
          `scripts/colab_pipeline/colab_bank_transfer.py split --chunk-mb 64`.
      Step 3 (Idempotent SHA-256-Verified Offload): Copies 15.23 GiB off C: to D:, verifies
          per-file SHA-256 digests 100%, writes `OFFLOAD_MANIFEST.json` on D:, and removes C:
          source files only after full verification and manifest persistence.
      Step 4 (Idempotent MIT `scrollprize/stos` Fetch): Downloads the MIT-licensed `scrollprize/stos`
          checkpoint, model/inference code, README, and LICENSE into
          `D:\vesuvius_data\external\stos_20261205\` and writes `STOS_WEIGHTS_MANIFEST.json`.

.PARAMETER DryRun
    After passing Step 1 (Dirty-Bit Gate) and Step 2 (Free Space + FAT32 Guard), report planned
    offload/split/download actions without writing to D: or deleting on C:.

.PARAMETER SkipOffload
    Skip Step 3 (C: -> D: offload).

.PARAMETER SkipStosFetch
    Skip Step 4 (`scrollprize/stos` fetch).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/maintenance/post_chkdsk_offload_and_stos_fetch.ps1 -DryRun

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/maintenance/post_chkdsk_offload_and_stos_fetch.ps1
#>

[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$SkipOffload,
    [switch]$SkipStosFetch
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Fat32MaxBytes = [int64]4000000000
$MinFreeBytes = [int64]25 * 1024 * 1024 * 1024
$RepoRoot = (Resolve-Path (Join-Path (Join-Path $PSScriptRoot '..') '..')).Path
$BankTransferPy = Join-Path (Join-Path (Join-Path $RepoRoot 'scripts') 'colab_pipeline') 'colab_bank_transfer.py'

$OffloadSpecs = @(
    [ordered]@{
        Name   = 'paris4-title-hunt-build'
        Source = 'C:\dev\projects\active\vesuvius-dec-open-source\paris4-title-hunt\build'
        Dest   = 'D:\vesuvius_data\offload_20261207\paris4-title-hunt-build'
    },
    [ordered]@{
        Name   = 'ink3d-blind-check-paired-face-volumes'
        Source = 'C:\vesuvius_staging\ink3d_blind_check_20261205\paired_face_volumes'
        Dest   = 'D:\vesuvius_data\cache\ink3d_blind_check\paired_face_volumes'
    }
)

$StosDestDir = 'D:\vesuvius_data\external\stos_20261205'
$StosFiles = @(
    [ordered]@{
        Name     = 'stos-25.57m-linear-fs4.pt'
        Url      = 'https://huggingface.co/scrollprize/stos/resolve/main/stos-25.57m-linear-fs4.pt'
        MinBytes = [int64]50000000
    },
    [ordered]@{
        Name     = 'README.md'
        Url      = 'https://huggingface.co/scrollprize/stos/resolve/main/README.md'
        MinBytes = [int64]100
    },
    [ordered]@{
        Name     = 'model.py'
        Url      = 'https://raw.githubusercontent.com/ScrollPrize/villa/main/vesuvius/src/vesuvius/ink_detection/stos/model.py'
        MinBytes = [int64]100
    },
    [ordered]@{
        Name     = 'infer.py'
        Url      = 'https://raw.githubusercontent.com/ScrollPrize/villa/main/vesuvius/src/vesuvius/ink_detection/stos/infer.py'
        MinBytes = [int64]100
    },
    [ordered]@{
        Name     = 'LICENSE'
        Url      = 'https://raw.githubusercontent.com/ScrollPrize/villa/main/LICENSE'
        MinBytes = [int64]100
    }
)

function Write-Utf8NoBom {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Content
    )
    $parent = Split-Path -Parent $Path
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $enc)
}

function Get-Sha256Lower {
    param([Parameter(Mandatory = $true)][string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-RelativePathCompat {
    param(
        [Parameter(Mandatory = $true)][string]$BaseDir,
        [Parameter(Mandatory = $true)][string]$TargetPath
    )
    $baseClean = $BaseDir.TrimEnd('\', '/') + '\'
    if ($TargetPath.StartsWith($baseClean, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $TargetPath.Substring($baseClean.Length)
    }
    throw "Path '$TargetPath' is not inside base directory '$BaseDir'."
}

function Invoke-SplitOversizedFile {
    param(
        [Parameter(Mandatory = $true)][string]$SourceFile,
        [Parameter(Mandatory = $true)][string]$PartsDir
    )
    if (-not (Test-Path -LiteralPath $BankTransferPy)) {
        throw "Required FAT32 splitter script not found: $BankTransferPy"
    }
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($null -ne $uvCmd) {
        & $uvCmd.Source 'run' '--no-sync' 'python' $BankTransferPy 'split' $SourceFile $PartsDir '--chunk-mb' '64'
    } else {
        $pyCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($null -eq $pyCmd) {
            throw "Neither 'uv' nor 'python' found in PATH to run $BankTransferPy"
        }
        & $pyCmd.Source $BankTransferPy 'split' $SourceFile $PartsDir '--chunk-mb' '64'
    }
    if ($LASTEXITCODE -ne 0) {
        throw "colab_bank_transfer.py split failed (exit $LASTEXITCODE) for $SourceFile"
    }
}

function Test-SplitPartsVerified {
    param(
        [Parameter(Mandatory = $true)][string]$PartsDir,
        [Parameter(Mandatory = $true)][string]$ExpectedFullSha,
        [Parameter(Mandatory = $true)][int64]$ExpectedFullBytes
    )
    $manifestPath = Join-Path $PartsDir 'parts_manifest.json'
    if (-not (Test-Path -LiteralPath $manifestPath)) {
        return $false
    }
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([int64]$manifest.tar_bytes -ne $ExpectedFullBytes) {
        return $false
    }
    if ($manifest.tar_sha256.ToLowerInvariant() -ne $ExpectedFullSha.ToLowerInvariant()) {
        return $false
    }
    $sumBytes = [int64]0
    foreach ($part in $manifest.parts) {
        $partPath = Join-Path $PartsDir $part.name
        if (-not (Test-Path -LiteralPath $partPath)) {
            return $false
        }
        $fi = Get-Item -LiteralPath $partPath
        if ($fi.Length -ne [int64]$part.bytes) {
            return $false
        }
        if ($fi.Length -ge $Fat32MaxBytes) {
            return $false
        }
        $gotSha = Get-Sha256Lower -Path $partPath
        if ($gotSha -ne $part.sha256.ToLowerInvariant()) {
            return $false
        }
        $sumBytes += $fi.Length
    }
    return ($sumBytes -eq $ExpectedFullBytes)
}

function Invoke-DownloadAtomic {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$DestPath,
        [Parameter(Mandatory = $true)][int64]$MinBytes
    )
    $parent = Split-Path -Parent $DestPath
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $tmpPath = $DestPath + '.part'
    if (Test-Path -LiteralPath $tmpPath) {
        Remove-Item -LiteralPath $tmpPath -Force
    }
    try {
        [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
        $curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($null -ne $curlCmd) {
            & $curlCmd.Source '-fSL' '--retry' '3' '--retry-delay' '2' '-o' $tmpPath $Url
            if ($LASTEXITCODE -ne 0) {
                throw "curl.exe failed (exit $LASTEXITCODE) downloading $Url"
            }
        } else {
            Invoke-WebRequest -Uri $Url -OutFile $tmpPath -UseBasicParsing
        }
        if (-not (Test-Path -LiteralPath $tmpPath)) {
            throw "Download produced no file for $Url"
        }
        $fi = Get-Item -LiteralPath $tmpPath
        if ($fi.Length -lt $MinBytes) {
            throw "Downloaded file too small ($($fi.Length) B < min $MinBytes B) for $Url"
        }
        if ($fi.Length -ge $Fat32MaxBytes) {
            throw "Downloaded file ($($fi.Length) B) exceeds FAT32 <4,000,000,000-byte guard for $Url"
        }
        Move-Item -LiteralPath $tmpPath -Destination $DestPath -Force
    } finally {
        if (Test-Path -LiteralPath $tmpPath) {
            Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
        }
    }
}

# ==============================================================================
# STEP 1: Hard Dirty-Bit Gate on D: (Fail Closed -> Exit 2)
# ==============================================================================
Write-Host "[Step 1/4] Querying NTFS/FAT32 dirty bit on D: ..."
$fsutilRaw = cmd /c "fsutil dirty query D: 2>&1"
$fsutilExit = $LASTEXITCODE
$fsutilText = (($fsutilRaw | ForEach-Object { $_.ToString() }) -join "`n").Trim()
Write-Host "  fsutil output (exit=$fsutilExit): $fsutilText"

$isExplicitlyClean = ($fsutilExit -eq 0) -and ($fsutilText -match 'NOT Dirty') -and (-not ($fsutilText -match '\bis Dirty\b'))
if (-not $isExplicitlyClean) {
    [Console]::Error.WriteLine("BLOCKED: Volume D: is NOT verified clean ('$fsutilText'). Run elevated 'chkdsk D: /f' first. Exiting fail-closed (code 2) with ZERO writes.")
    exit 2
}
Write-Host "  PASS: Volume D: explicitly reported NOT Dirty."

# ==============================================================================
# STEP 2: Free Space (>= 25 GiB) + FAT32 (< 4,000,000,000 B) Guard
# ==============================================================================
Write-Host "[Step 2/4] Checking D: free space (>= 25 GiB) and FAT32 <4,000,000,000 B guard ..."
$driveD = [System.IO.DriveInfo]::new('D')
if (-not $driveD.IsReady) {
    [Console]::Error.WriteLine("BLOCKED: Drive D: is not ready.")
    exit 3
}
$freeBytes = [int64]$driveD.AvailableFreeSpace
$freeGiB = [math]::Round($freeBytes / 1GB, 2)
Write-Host ("  D: free space = {0:N2} GiB ({1:N0} bytes); required >= 25.00 GiB" -f $freeGiB, $freeBytes)
if ($freeBytes -lt $MinFreeBytes) {
    [Console]::Error.WriteLine(("BLOCKED: Insufficient free space on D: ({0:N2} GiB < 25.00 GiB)." -f $freeGiB))
    exit 3
}

$PlannedInventory = @()
if (-not $SkipOffload) {
    foreach ($spec in $OffloadSpecs) {
        $src = $spec.Source
        $dst = $spec.Dest
        if (-not (Test-Path -LiteralPath $src)) {
            $existingManifest = Join-Path $dst 'OFFLOAD_MANIFEST.json'
            if (Test-Path -LiteralPath $existingManifest) {
                Write-Host "  [Idempotent] Source already removed and manifest present: $existingManifest"
                continue
            }
            Write-Warning "  Source path missing and no destination manifest found: $src"
            continue
        }
        $files = @(Get-ChildItem -LiteralPath $src -Recurse -File | Sort-Object FullName)
        $totalBytes = [int64]0
        $oversized = @()
        foreach ($f in $files) {
            $totalBytes += $f.Length
            if ($f.Length -ge $Fat32MaxBytes) {
                $oversized += $f
            }
        }
        Write-Host ("  [{0}] {1} files, {2:N2} GiB ({3:N0} B), oversized (>=4e9 B): {4}" -f $spec.Name, $files.Count, ($totalBytes / 1GB), $totalBytes, $oversized.Count)
        foreach ($ov in $oversized) {
            Write-Host ("    FAT32 SPLIT REQUIRED (--chunk-mb 64): {0} ({1:N0} B)" -f $ov.FullName, $ov.Length)
        }
        $PlannedInventory += [ordered]@{
            Spec       = $spec
            Files      = $files
            TotalBytes = $totalBytes
            Oversized  = $oversized
        }
    }
}

# ==============================================================================
# STEP 3: Idempotent SHA-256-Verified Offload (15.23 GiB off C: -> D:)
# ==============================================================================
if ($SkipOffload) {
    Write-Host "[Step 3/4] Skipped (-SkipOffload)."
} else {
    Write-Host "[Step 3/4] Running SHA-256-verified offload (DryRun=$DryRun) ..."
    foreach ($item in $PlannedInventory) {
        $spec = $item.Spec
        $srcRoot = $spec.Source
        $dstRoot = $spec.Dest
        $files = $item.Files
        $manifestPath = Join-Path $dstRoot 'OFFLOAD_MANIFEST.json'

        if ($DryRun) {
            Write-Host ("  [DryRun] Would offload {0} files ({1:N2} GiB): {2} -> {3}" -f $files.Count, ($item.TotalBytes / 1GB), $srcRoot, $dstRoot)
            if ($item.Oversized.Count -gt 0) {
                Write-Host ("  [DryRun] Would split {0} file(s) >= 4,000,000,000 B via colab_bank_transfer.py split --chunk-mb 64" -f $item.Oversized.Count)
            }
            Write-Host "  [DryRun] Would verify per-file SHA-256 100%, write $manifestPath, then remove verified C: sources."
            continue
        }

        if (-not (Test-Path -LiteralPath $dstRoot)) {
            New-Item -ItemType Directory -Path $dstRoot -Force | Out-Null
        }

        $manifestEntries = New-Object System.Collections.Generic.List[object]
        $verifiedSources = New-Object System.Collections.Generic.List[string]
        $reusedCount = 0
        $copiedCount = 0
        $splitCount = 0

        foreach ($f in $files) {
            $relPath = Get-RelativePathCompat -BaseDir $srcRoot -TargetPath $f.FullName
            $srcSha = Get-Sha256Lower -Path $f.FullName

            if ($f.Length -ge $Fat32MaxBytes) {
                $partsDir = Join-Path $dstRoot ($relPath + '.fat32_parts')
                if (Test-SplitPartsVerified -PartsDir $partsDir -ExpectedFullSha $srcSha -ExpectedFullBytes $f.Length) {
                    $reusedCount++
                } else {
                    if (Test-Path -LiteralPath $partsDir) {
                        Remove-Item -LiteralPath $partsDir -Recurse -Force
                    }
                    Invoke-SplitOversizedFile -SourceFile $f.FullName -PartsDir $partsDir
                    if (-not (Test-SplitPartsVerified -PartsDir $partsDir -ExpectedFullSha $srcSha -ExpectedFullBytes $f.Length)) {
                        throw "FAT32 split verification failed for $($f.FullName) -> $partsDir"
                    }
                    $splitCount++
                }
                $manifestEntries.Add([ordered]@{
                    rel_path = $relPath.Replace('\', '/')
                    bytes    = [int64]$f.Length
                    sha256   = $srcSha
                    split    = $true
                    dest_rel = ($relPath + '.fat32_parts').Replace('\', '/')
                    verified = $true
                })
                $verifiedSources.Add($f.FullName)
            } else {
                $dstFile = Join-Path $dstRoot $relPath
                $dstParent = Split-Path -Parent $dstFile
                if (-not (Test-Path -LiteralPath $dstParent)) {
                    New-Item -ItemType Directory -Path $dstParent -Force | Out-Null
                }

                $alreadyValid = $false
                if (Test-Path -LiteralPath $dstFile) {
                    $dfi = Get-Item -LiteralPath $dstFile
                    if ($dfi.Length -eq $f.Length) {
                        $existingSha = Get-Sha256Lower -Path $dstFile
                        if ($existingSha -eq $srcSha) {
                            $alreadyValid = $true
                            $reusedCount++
                        }
                    }
                }

                if (-not $alreadyValid) {
                    $tmpDst = $dstFile + '.copying'
                    if (Test-Path -LiteralPath $tmpDst) {
                        Remove-Item -LiteralPath $tmpDst -Force
                    }
                    Copy-Item -LiteralPath $f.FullName -Destination $tmpDst -Force
                    $dstSha = Get-Sha256Lower -Path $tmpDst
                    if ($dstSha -ne $srcSha) {
                        Remove-Item -LiteralPath $tmpDst -Force -ErrorAction SilentlyContinue
                        throw "SHA-256 mismatch copying $($f.FullName): src=$srcSha dst=$dstSha"
                    }
                    Move-Item -LiteralPath $tmpDst -Destination $dstFile -Force
                    $copiedCount++
                }

                $manifestEntries.Add([ordered]@{
                    rel_path = $relPath.Replace('\', '/')
                    bytes    = [int64]$f.Length
                    sha256   = $srcSha
                    split    = $false
                    dest_rel = $relPath.Replace('\', '/')
                    verified = $true
                })
                $verifiedSources.Add($f.FullName)
            }
        }

        if ($verifiedSources.Count -ne $files.Count) {
            throw "Verification count mismatch for $($spec.Name): $($verifiedSources.Count) != $($files.Count); aborting before any C: deletion."
        }

        $manifestObj = [ordered]@{
            schema         = 'vesuvius_offload_manifest_v1'
            created_utc    = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            name           = $spec.Name
            source_root    = $srcRoot
            dest_root      = $dstRoot
            total_files    = $manifestEntries.Count
            total_bytes    = [int64]$item.TotalBytes
            copied_files   = $copiedCount
            split_files    = $splitCount
            reused_files   = $reusedCount
            verified_100pc = $true
            files          = $manifestEntries.ToArray()
        }
        $manifestJson = $manifestObj | ConvertTo-Json -Depth 6
        Write-Utf8NoBom -Path $manifestPath -Content $manifestJson
        if (-not (Test-Path -LiteralPath $manifestPath)) {
            throw "Failed to persist offload manifest at $manifestPath; aborting before any C: deletion."
        }

        Write-Host ("  [{0}] 100% SHA-256 verified ({1} copied, {2} split, {3} reused); manifest written: {4}" -f $spec.Name, $copiedCount, $splitCount, $reusedCount, $manifestPath)
        Write-Host ("  [{0}] Removing verified source files on C: ..." -f $spec.Name)
        foreach ($srcFile in $verifiedSources) {
            Remove-Item -LiteralPath $srcFile -Force
        }
        # Clean up empty source directories bottom-up
        $remainingDirs = @(Get-ChildItem -LiteralPath $srcRoot -Recurse -Directory -ErrorAction SilentlyContinue | Sort-Object { $_.FullName.Length } -Descending)
        foreach ($d in $remainingDirs) {
            if (@(Get-ChildItem -LiteralPath $d.FullName -Force).Count -eq 0) {
                Remove-Item -LiteralPath $d.FullName -Force
            }
        }
        if ((Test-Path -LiteralPath $srcRoot) -and (@(Get-ChildItem -LiteralPath $srcRoot -Force).Count -eq 0)) {
            Remove-Item -LiteralPath $srcRoot -Force
        }
        Write-Host ("  [{0}] Offload complete and verified." -f $spec.Name)
    }
}

# ==============================================================================
# STEP 4: Idempotent MIT `scrollprize/stos` Fetch -> D:\vesuvius_data\external\stos_20261205\
# ==============================================================================
if ($SkipStosFetch) {
    Write-Host "[Step 4/4] Skipped (-SkipStosFetch)."
} else {
    Write-Host "[Step 4/4] Fetching MIT scrollprize/stos artifacts -> $StosDestDir (DryRun=$DryRun) ..."
    $stosManifestPath = Join-Path $StosDestDir 'STOS_WEIGHTS_MANIFEST.json'

    if ($DryRun) {
        foreach ($sf in $StosFiles) {
            $dstFile = Join-Path $StosDestDir $sf.Name
            $existsTag = if (Test-Path -LiteralPath $dstFile) { 'exists (would validate/skip)' } else { 'missing (would download)' }
            Write-Host ("  [DryRun] {0} <- {1} [{2}]" -f $dstFile, $sf.Url, $existsTag)
        }
        Write-Host "  [DryRun] Would write SHA-256 manifest: $stosManifestPath"
    } else {
        if (-not (Test-Path -LiteralPath $StosDestDir)) {
            New-Item -ItemType Directory -Path $StosDestDir -Force | Out-Null
        }

        $priorHashes = @{}
        if (Test-Path -LiteralPath $stosManifestPath) {
            try {
                $prev = Get-Content -LiteralPath $stosManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($null -ne $prev.files) {
                    foreach ($prop in $prev.files.PSObject.Properties) {
                        if ($null -ne $prop.Value.sha256) {
                            $priorHashes[$prop.Name] = $prop.Value.sha256.ToLowerInvariant()
                        }
                    }
                }
            } catch {
                Write-Warning "  Existing STOS_WEIGHTS_MANIFEST.json unreadable; will revalidate files fresh."
            }
        }

        $fileRecords = [ordered]@{}
        foreach ($sf in $StosFiles) {
            $dstFile = Join-Path $StosDestDir $sf.Name
            $needDownload = $true

            if (Test-Path -LiteralPath $dstFile) {
                $fi = Get-Item -LiteralPath $dstFile
                if ($fi.Length -ge $sf.MinBytes -and $fi.Length -lt $Fat32MaxBytes) {
                    $curSha = Get-Sha256Lower -Path $dstFile
                    if ($priorHashes.ContainsKey($sf.Name)) {
                        if ($curSha -eq $priorHashes[$sf.Name]) {
                            Write-Host ("  [Skip/Valid] {0} ({1:N0} B, sha256={2}...)" -f $sf.Name, $fi.Length, $curSha.Substring(0, 12))
                            $needDownload = $false
                        } else {
                            Write-Warning ("  [Redownload] {0} SHA-256 drifted from manifest; re-fetching." -f $sf.Name)
                        }
                    } else {
                        Write-Host ("  [Skip/Present] {0} ({1:N0} B, sha256={2}...)" -f $sf.Name, $fi.Length, $curSha.Substring(0, 12))
                        $needDownload = $false
                    }
                }
            }

            if ($needDownload) {
                Write-Host ("  [Fetch] {0} <- {1}" -f $sf.Name, $sf.Url)
                Invoke-DownloadAtomic -Url $sf.Url -DestPath $dstFile -MinBytes $sf.MinBytes
            }

            $finalInfo = Get-Item -LiteralPath $dstFile
            $finalSha = Get-Sha256Lower -Path $dstFile
            $fileRecords[$sf.Name] = [ordered]@{
                path   = $dstFile
                url    = $sf.Url
                bytes  = [int64]$finalInfo.Length
                sha256 = $finalSha
            }
        }

        $stosManifest = [ordered]@{
            schema            = 'vesuvius_stos_weights_manifest_v1'
            created_utc       = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            source_repo       = 'https://huggingface.co/scrollprize/stos'
            villa_code_url    = 'https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/ink_detection/stos'
            license           = 'MIT'
            training_scrolls  = @('PHerc1667', 'PHerc0139', 'PHercParis4', 'PHerc0814', 'PHerc0009B', 'PHerc0500P2')
            gp13_overlap      = $false
            checkpoint_file   = 'stos-25.57m-linear-fs4.pt'
            checkpoint_sha256 = $fileRecords['stos-25.57m-linear-fs4.pt'].sha256
            files             = $fileRecords
        }
        Write-Utf8NoBom -Path $stosManifestPath -Content ($stosManifest | ConvertTo-Json -Depth 6)
        Write-Host ("  Wrote manifest: {0} (checkpoint sha256={1})" -f $stosManifestPath, $stosManifest.checkpoint_sha256)
    }
}

Write-Host "ALL STEPS COMPLETE."
exit 0
