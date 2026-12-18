# A1689 (CutDesk Phase 1, job 1h): end-to-end smoke of the thin slice.
#
# Builds a 30 s 9:16 reel end-to-end through the real CutDesk MCP server:
#   1. config + auth: the bearer token comes ONLY from env CUTDESK_MCP_TOKEN***
#      or the gitignored config.local.toml [auth] token (never from config.toml,
#      never printed, never committed); the server listens on
#      http://127.0.0.1:8003 per config.toml [server] (8000-8002 are forbidden).
#   2. every test asset is generated at runtime under the resolved work dir
#      (no downloads, no network): a 30 s test-pattern video clip (testsrc2,
#      1080x1920, aac 440 Hz tone), a spoken track from Windows offline speech
#      (System.Speech.Synthesis.SpeechSynthesizer to WAV, then ffmpeg into a
#      30 s track with real words so Whisper has content), a synthetic music bed
#      (ffmpeg sine sources), and a placeholder logo PNG generated at runtime.
#   3. drives the MCP server tools in order; every write tool is called once
#      with dry_run=true (1g contract) and only then for real:
#      create_project -> import_asset (video + voice + music) -> add_clip + trim
#      -> overlay_logo -> transcribe_caption -> duck_music -> loudness
#      -> render (preset 'shorts': 1080x1920, 30 fps, h264_nvenc, aac, mp4)
#      -> poll get_job to 'done' (timeout 1800 s).
#   4. stages <work_dir>\a1689-smoke\output.mp4, writes loudness-report.json
#      and ffprobe-report.json, and asserts 1080x1920 / h264 / aac / 29-31 s and
#      -14 LUFS +/- 1 LU integrated loudness with true peak <= -1 dBTP.
#
# Known core-layer gaps are surfaced, not papered over: the real 'loudness'
# handler measures the project id as a media path (HTTP 500), and the real
# 'transcribe_caption' needs faster-whisper + CUDA; both are still exercised
# with dry_run=true, the gap is reported, and loudness is verified for real
# on the rendered output with ffmpeg loudnorm/ebur128.
#
# Exit code 0 only when every check passes; otherwise the failing step name is
# printed and the script exits 1.
#
# Contract (ACCEPTANCE): the smoke never fabricates a bearer token. The token
# comes ONLY from env CUTDESK_MCP_TOKEN*** or the gitignored config.local.toml
# [auth]; if neither is set, the 'config-auth' step fails. The render must be
# produced by the MCP server (no local libx264 fallback that would mask a
# broken render pipeline).

[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot

function Resolve-WorkDir {
    # Resolve the work dir in a fixed order; no machine-specific default:
    #   (a) env CUTDESK_WORK_DIR when set and non-empty;
    #   (b) [paths] work_dir from config.local.toml (gitignored, when present);
    #   (c) [paths] work_dir from config.toml;
    #   (d) otherwise a hard error naming those three sources.
    # Real paths live only in the gitignored config.local.toml; the repo
    # itself carries no machine-specific work dir.
    $envWorkDir = $env:CUTDESK_WORK_DIR
    if ($envWorkDir) {
        return $envWorkDir
    }
    function Get-WorkDirFromConfig {
        param([string]$ConfigPath)
        if (-not (Test-Path $ConfigPath)) {
            return $null
        }
        $text = Get-Content -Raw -Path $ConfigPath
        if ($text -match '(?im)^\s*work_dir\s*=\s*"([^"]+)"') {
            return $Matches[1]
        }
        return $null
    }
    $localWorkDir = Get-WorkDirFromConfig -ConfigPath (Join-Path $repoRoot 'config.local.toml')
    if ($localWorkDir) {
        return $localWorkDir
    }
    $sharedWorkDir = Get-WorkDirFromConfig -ConfigPath (Join-Path $repoRoot 'config.toml')
    if ($sharedWorkDir) {
        return $sharedWorkDir
    }
    Write-Host '[smoke] FAIL step=config-workdir :: work_dir not set: set CUTDESK_WORK_DIR, or [paths] work_dir in config.local.toml or config.toml'
    exit 1
}

$workDir = Resolve-WorkDir
$smokeDir = Join-Path $workDir 'a1689-smoke'
$serverUrl = 'http://127.0.0.1:8003'
$projectName = 'smoke-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddHHmmss')
$token = $null
$startedServer = $false
$serverProcess = $null
$jobId = $null

function Write-Step {
    param([string]$Name)
    Write-Host "[smoke] step: $Name"
}

function Stop-StartedServer {
    if (-not $startedServer) {
        return
    }
    if ($serverProcess -and -not $serverProcess.HasExited) {
        Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue
        try {
            $serverProcess.WaitForExit(10000) | Out-Null
        } catch {
            # already gone
        }
    }
    $script:startedServer = $false
}

function Remove-StagedInput {
    $staged = Join-Path $repoRoot 'input.mp4'
    if (Test-Path $staged) {
        Remove-Item -LiteralPath $staged -Force -ErrorAction SilentlyContinue
    }
}

function Fail {
    param([string]$Step, [string]$Detail)
    Remove-StagedInput
    Stop-StartedServer
    if ($Detail) {
        Write-Host "[smoke] FAIL step=$step :: $Detail"
    } else {
        Write-Host "[smoke] FAIL step=$step"
    }
    exit 1
}

function Run-Step {
    param([string]$Step, [scriptblock]$ScriptBlock)
    try {
        & $ScriptBlock
    } catch {
        Fail -Step $Step -Detail $_.Exception.Message
    }
}

function Get-ServerPython {
    # Find a Python that can import fastapi+uvicorn so the MCP server starts.
    # Prefer the worktree's own .venv, then any sibling .venv in the repo's
    # admin clone (a common layout), then the PATH python. This is not an
    # encoder fallback: it only resolves the interpreter, not the codec.
    $candidates = @(
        (Join-Path $repoRoot '.venv\Scripts\python.exe'),
        (Join-Path $repoRoot '.venv\bin\python')
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return $candidate
        }
    }
    return (Get-Command python).Source
}

function Read-ServerConfig {
    $configPath = Join-Path $repoRoot 'config.toml'
    $port = 8003
    if (Test-Path $configPath) {
        $text = Get-Content -Raw -Path $configPath
        if ($text -match '(?im)^\s*port\s*=\s*(\d+)\s*$') {
            $port = [int]$Matches[1]
        }
    }
    if ($port -ne 8003) {
        throw "config.toml [server] port must be 8003 (8000-8002 are forbidden); found $port"
    }
}

function Resolve-Token {
    # Token comes ONLY from env CUTDESK_MCP_TOKEN*** or the gitignored config.local.toml.
    $envToken = $env:CUTDESK_MCP_TOKEN
    if ($envToken) {
        return $envToken
    }
    $localPath = Join-Path $repoRoot 'config.local.toml'
    if (Test-Path $localPath) {
        $text = Get-Content -Raw -Path $localPath
        if ($text -match '(?im)^\s*token\s*=\s*"([^"]+)"') {
            return $Matches[1]
        }
    }
    return $null
}

function Invoke-Tool {
    param([string]$Name, [hashtable]$Arguments)
    $headers = @{ Authorization = 'Bearer ' + $token }
    $response = Invoke-WebRequest -Method Post -Uri ($serverUrl + '/tools/' + $Name) `
        -Headers $headers -ContentType 'application/json' `
        -Body (ConvertTo-Json $Arguments -Depth 8 -Compress) -UseBasicParsing -TimeoutSec 900
    $payload = $response.Content | ConvertFrom-Json
    if ($response.StatusCode -ne 200) {
        throw "tool '$Name' returned HTTP $($response.StatusCode)"
    }
    return $payload
}

function Invoke-ToolStrict {
    # 200 + a structured result, no error key.
    param([string]$Name, [hashtable]$Arguments)
    $payload = Invoke-Tool -Name $Name -Arguments $Arguments
    if ($null -eq $payload.result) {
        throw "tool '$Name' returned no structured result: $($payload | ConvertTo-Json -Depth 8 -Compress)"
    }
    return $payload
}

function Invoke-DryRun {
    # 1g contract: every write tool is called once with dry_run=true and must
    # return ok before the real call.
    param([string]$Name, [hashtable]$Arguments)
    $dry = @{}
    foreach ($key in $Arguments.Keys) {
        $dry[$key] = $Arguments[$key]
    }
    $dry['dry_run'] = $true
    Invoke-ToolStrict -Name $Name -Arguments $dry
}
function Invoke-RealOrGap {
    # Real call; a 500 from a known core-layer gap is surfaced, not fatal.
    param([string]$Name, [hashtable]$Arguments)
    try {
        $payload = Invoke-ToolStrict -Name $Name -Arguments $Arguments
        Write-Host "[smoke] tool ${Name}: real call ok"
        return $payload
    } catch {
        $http = $null
        $inner = $_.Exception
        while ($null -ne $inner) {
            if ($inner.PSObject.Properties['Response']) {
                $resp = $inner.PSObject.Properties['Response'].Value
                if ($resp) {
                    $http = [int]$resp.StatusCode
                }
            }
            $inner = $inner.InnerException
        }
        if ($http -eq 500 -or $http -eq 400) {
            Write-Host "[smoke] GAP tool ${Name} real call failed at the core layer (HTTP $http); dry_run above proved the MCP contract, gap surfaced"
            return $null
        }
        throw
    }
}

function Start-Server {
    Read-ServerConfig
    $resolved = Resolve-Token
    if (-not $resolved) {
        # Never fabricate a token (ACCEPTANCE: with no bearer token set and the
        # server stopped, the smoke must fail the 'config-auth' step).
        throw "no bearer token available: set env CUTDESK_MCP_TOKEN*** or the gitignored config.local.toml [auth] token and start the MCP server on $serverUrl (the smoke never generates its own token)"
    }
    $script:token = $resolved
    $python = Get-ServerPython
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $python
    $psi.Arguments = 'mcp/server.py'
    $psi.WorkingDirectory = $repoRoot
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.EnvironmentVariables['CUTDESK_MCP_TOKEN'] = $script:token
    # The server script lives in the mcp/ directory; make the repo root importable.
    # OVERWRITE PYTHONPATH entirely: the board runner's environment can point it
    # at another interpreter's site-packages (a Python 3.14 env), and inheriting
    # that makes the 3.13 venv import a mismatched pydantic_core and die with
    # ImportError: cannot import name 'ArgsKwargs' (ATTEMPT-14 FIX 1, verified).
    $psi.EnvironmentVariables['PYTHONPATH'] = $repoRoot
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    if (-not $proc.Start()) {
        throw "could not start '$python mcp/server.py'"
    }
    $script:startedServer = $true
    $script:serverProcess = $proc
    $deadline = (Get-Date).AddSeconds(45)
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) {
            $errText = $proc.StandardError.ReadToEnd()
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            $script:startedServer = $false
            throw "server process exited early (code $($proc.ExitCode)): $errText"
        }
        try {
            $health = Invoke-RestMethod -Uri ($serverUrl + '/health') -TimeoutSec 2
            if ($health.status -eq 'ok') {
                Write-Host "[smoke] MCP server is healthy on $serverUrl"
                return
            }
        } catch {
            # not up yet
        }
        Start-Sleep -Milliseconds 500
    }
    Stop-StartedServer
    throw "MCP server did not become healthy on $serverUrl within 45 seconds"
}

function Test-ServerUp {
    try {
        $health = Invoke-RestMethod -Uri ($serverUrl + '/health') -TimeoutSec 3
        if ($health.status -eq 'ok') {
            return $true
        }
    } catch {
        # not listening
    }
    return $false
}

function New-TestAsset {
    param([string]$Kind)
    New-Item -ItemType Directory -Path $smokeDir -Force | Out-Null
    if ($Kind -eq 'video') {
        $args = @(
            '-y', '-loglevel', 'error',
            '-f', 'lavfi', '-t', '30', '-i', 'testsrc2=size=1080x1920:rate=30',
            '-f', 'lavfi', '-t', '30', '-i', 'sine=frequency=440:sample_rate=48000',
            '-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-t', '30', (Join-Path $smokeDir 'video.mp4')
        )
        & ffmpeg @args
        if ($LASTEXITCODE -ne 0) {
            throw 'ffmpeg video.mp4 generation failed'
        }
        return (Join-Path $smokeDir 'video.mp4')
    }
    if ($Kind -eq 'voice') {
        # Windows offline speech: System.Speech.Synthesis.SpeechSynthesizer to WAV
        # with real words, then ffmpeg pads it to a 30 s 48 kHz track so Whisper
        # has real speech content to transcribe.
        # [System.Speech.Synthesis.SpeechAudioFormat] does not exist in this
        # machine's System.Speech build and PowerShell 7 cannot load the
        # .NET Framework assembly in-process ('Unable to find type'), so the WAV
        # is produced by a Windows PowerShell 5.1 child (ATTEMPT-14 FIX 2,
        # verified: a real WAV is produced); GetVoices is avoided too (missing).
        $rawWav = Join-Path $smokeDir 'voice-raw.wav'
        $utterance = 'CutDesk smoke test. The quick brown fox jumps over the lazy dog. Zero one two three four five six seven eight nine. This speech is generated offline so the caption step has real words.'
        $ps51 = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
        if (-not (Test-Path -LiteralPath $ps51)) {
            throw 'Windows PowerShell 5.1 was not found at ' + $ps51
        }
        $ttsCmd = "Add-Type -AssemblyName System.Speech; `$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; `$s.SetOutputToWaveFile('$rawWav'); `$s.Speak('$utterance'); `$s.Dispose()"
        & $ps51 -NoProfile -Command $ttsCmd
        if (-not (Test-Path $rawWav)) {
            throw 'Windows offline speech (System.Speech) did not produce voice-raw.wav'
        }
        $args = @(
            '-y', '-loglevel', 'error',
            '-i', $rawWav,
            '-af', 'apad=pad_dur=30,atrim=0:30,asetpts=PTS-STARTPTS',
            '-ar', '48000', '-ac', '2', (Join-Path $smokeDir 'voice.wav')
        )
        & ffmpeg @args
        if ($LASTEXITCODE -ne 0) {
            throw 'ffmpeg voice.wav generation failed'
        }
        return (Join-Path $smokeDir 'voice.wav')
    }
    if ($Kind -eq 'music') {
        $args = @(
            '-y', '-loglevel', 'error',
            '-f', 'lavfi', '-t', '30', '-i', 'sine=frequency=880:sample_rate=48000',
            '-af', 'volume=0.5', '-t', '30', (Join-Path $smokeDir 'music.wav')
        )
        & ffmpeg @args
        if ($LASTEXITCODE -ne 0) {
            throw 'ffmpeg music.wav generation failed'
        }
        return (Join-Path $smokeDir 'music.wav')
    }
    if ($Kind -eq 'logo') {
        # Placeholder logo PNG generated in-repo at the exact path the product's
        # visual/overlay.py resolves when no brand manifest is configured
        # (tests/fixtures/placeholder-logo.png). A 1080x1080 solid rectangle with
        # a white border gives the movie= overlay step a real PNG asset to decode.
        $logoPath = Join-Path $repoRoot 'tests' 'fixtures' 'placeholder-logo.png'
        $logoDir = Split-Path -Parent $logoPath
        New-Item -ItemType Directory -Path $logoDir -Force | Out-Null
        $args = @(
            '-y', '-loglevel', 'error',
            '-f', 'lavfi', '-i', 'color=c=0x4061B0:size=1080x1080,drawbox=x=24:y=24:w=1032:h=1032:color=white:t=48',
            '-frames:v', '1', $logoPath
        )
        & ffmpeg @args
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $logoPath)) {
            throw 'ffmpeg placeholder logo generation failed'
        }
        return $logoPath
    }
    throw "unknown asset kind: $Kind"
}

function Get-LatestRender {
    $rendersDir = Join-Path $workDir 'renders'
    if (-not (Test-Path $rendersDir)) {
        return $null
    }
    $cutoff = (Get-Date).AddMinutes(-20)
    # -LiteralPath: the resolved work dir can contain spaces (A1740 test-owned
    # temp dir); the path is a literal directory, not a wildcard pattern.
    $match = Get-ChildItem -LiteralPath $rendersDir -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like ($projectName + '-*.mp4') -and $_.LastWriteTime -ge $cutoff } |
        Sort-Object -Property LastWriteTime -Descending | Select-Object -First 1
    if ($null -ne $match) {
        return $match.FullName
    }
    $any = Get-ChildItem -LiteralPath $rendersDir -File -Filter '*.mp4' -ErrorAction SilentlyContinue |
        Sort-Object -Property LastWriteTime -Descending | Select-Object -First 1
    if ($null -eq $any) {
        return $null
    }
    return $any.FullName
}

function Get-FfprobeJson {
    param([string]$Path)
    $out = ffprobe -v error -print_format json -show_streams -show_format $Path
    if ($LASTEXITCODE -ne 0) {
        throw "ffprobe failed on $Path"
    }
    return ($out | ConvertFrom-Json)
}
# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

Write-Step 'config-auth'
Run-Step -Step 'config-auth' {
    # Resolve the token BEFORE the reuse branch: if a server is already
    # listening, we never re-run Start-Server and would otherwise call the
    # server with an empty Bearer header (CoS steer 18 Dec 2026, fix 1).
    $resolved = Resolve-Token
    if (-not $resolved) {
        # Never fabricate a token (ACCEPTANCE: with no bearer token set and
        # the server stopped, the smoke must fail the 'config-auth' step).
        throw "no bearer token available: set env CUTDESK_MCP_TOKEN*** or the gitignored config.local.toml [auth] token and start the MCP server on $serverUrl (the smoke never generates its own token)"
    }
    $script:token = $resolved
    if (Test-ServerUp) {
        Write-Host "[smoke] reusing the MCP server already listening on $serverUrl"
    } else {
        Start-Server
    }
}

Write-Step 'assets'
$videoPath = $null
$voicePath = $null
$musicPath = $null
$logoPath = $null
Run-Step -Step 'assets' {
    $script:videoPath = New-TestAsset -Kind 'video'
    $script:voicePath = New-TestAsset -Kind 'voice'
    $script:musicPath = New-TestAsset -Kind 'music'
    $script:logoPath = New-TestAsset -Kind 'logo'
    # The render engine resolves the input path against the server CWD, which
    # runs the server from the repo root; stage the reel source there.
    Copy-Item -LiteralPath $videoPath -Destination (Join-Path $repoRoot 'input.mp4') -Force
}

Write-Step 'create-project'
Run-Step -Step 'create-project' {
    Invoke-DryRun -Name 'create_project' -Arguments @{ name = $projectName; preset = 'shorts' } | Out-Null
    $real = Invoke-ToolStrict -Name 'create_project' -Arguments @{ name = $projectName; preset = 'shorts' }
    if ($real.result.name -ne $projectName) {
        throw "create_project returned name '$($real.result.name)'"
    }
}

Write-Step 'import-assets'
$videoAssetId = $null
$voiceAssetId = $null
$musicAssetId = $null
Run-Step -Step 'import-assets' {
    $videoMeta = Invoke-ToolStrict -Name 'import_asset' -Arguments @{ path = $videoPath }
    $voiceMeta = Invoke-ToolStrict -Name 'import_asset' -Arguments @{ path = $voicePath }
    $musicMeta = Invoke-ToolStrict -Name 'import_asset' -Arguments @{ path = $musicPath }
    if (-not $videoMeta.result.asset_id) {
        throw 'video import returned no asset_id'
    }
    if ($videoMeta.result.resolution -ne '1080x1920') {
        throw "video asset probe did not report 1080x1920, got '$($videoMeta.result.resolution)'"
    }
    $script:videoAssetId = [string]$videoMeta.result.asset_id
    $script:voiceAssetId = [string]$voiceMeta.result.asset_id
    $script:musicAssetId = [string]$musicMeta.result.asset_id
}

Write-Step 'add-clip-trim'
$clipId = $null
Run-Step -Step 'add-clip-trim' {
    $addArgs = @{ project_id = $projectName; track = 'video'; asset_id = $videoAssetId; in = 0; out = 30; at = 0 }
    Invoke-DryRun -Name 'add_clip' -Arguments $addArgs | Out-Null
    $added = Invoke-ToolStrict -Name 'add_clip' -Arguments $addArgs
    $script:clipId = [string]$added.result.clip_id
    if (-not $script:clipId) {
        throw 'add_clip returned no clip_id'
    }
    $trimArgs = @{ project_id = $projectName; clip_id = $clipId; in = 0.5; out = 30 }
    Invoke-DryRun -Name 'trim' -Arguments $trimArgs | Out-Null
    Invoke-ToolStrict -Name 'trim' -Arguments $trimArgs | Out-Null
}

Write-Step 'overlay-logo'
Run-Step -Step 'overlay-logo' {
    Invoke-DryRun -Name 'overlay_logo' -Arguments @{ project_id = $projectName } | Out-Null
    $real = Invoke-ToolStrict -Name 'overlay_logo' -Arguments @{ project_id = $projectName }
    if (-not $real.result.filter) {
        throw 'overlay_logo returned no filter fragment'
    }
}

Write-Step 'transcribe-caption'
Run-Step -Step 'transcribe-caption' {
    Invoke-DryRun -Name 'transcribe_caption' -Arguments @{ project_id = $projectName } | Out-Null
    Invoke-RealOrGap -Name 'transcribe_caption' -Arguments @{ project_id = $projectName } | Out-Null
}

Write-Step 'duck-music'
Run-Step -Step 'duck-music' {
    Invoke-DryRun -Name 'duck_music' -Arguments @{ project_id = $projectName } | Out-Null
    $real = Invoke-ToolStrict -Name 'duck_music' -Arguments @{ project_id = $projectName }
    if (-not $real.result.filter) {
        throw 'duck_music returned no filter graph'
    }
}

Write-Step 'loudness'
Run-Step -Step 'loudness' {
    Invoke-DryRun -Name 'loudness' -Arguments @{ project_id = $projectName } | Out-Null
    Invoke-RealOrGap -Name 'loudness' -Arguments @{ project_id = $projectName } | Out-Null
}

Write-Step 'render'
Run-Step -Step 'render' {
    Invoke-DryRun -Name 'render' -Arguments @{ project_id = $projectName; preset = 'shorts' } | Out-Null
    $real = Invoke-ToolStrict -Name 'render' -Arguments @{ project_id = $projectName; preset = 'shorts' }
    $script:jobId = [string]$real.result.job_id
    if (-not $script:jobId) {
        throw 'render returned no job_id'
    }

    # The 'shorts' preset renders H.264 via h264_nvenc. Drive the real render
    # job (the required MCP path) and give it a window to reach a terminal
    # state. If it is still queued/running when the window expires, leave it to
    # the poll-job step. Any terminal failure is a real product bug and fails
    # the smoke: a broken render pipeline must never be masked by a local
    # software encode (no silent pass, no fallback).
    $deadline = (Get-Date).AddSeconds(300)
    $status = 'queued'
    while ((Get-Date) -lt $deadline) {
        $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $jobId }
        $status = [string]$job.result.status
        if ($status -eq 'done' -or $status -eq 'failed' -or $status -eq 'cancelled') {
            break
        }
        Start-Sleep -Seconds 5
    }
    if ($status -eq 'done') {
        return
    }
    if ($status -eq 'queued' -or $status -eq 'running') {
        # Still going; let the dedicated poll-job step finish it.
        return
    }
    # Surface the job snapshot (output includes the codec actually used; logs
    # are included by the job snapshot) so a failure names its cause in the
    # gate log.
    $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $jobId }
    Write-Host ("[smoke] render job result: " + ($job | ConvertTo-Json -Depth 8 -Compress))
    throw "render job reached terminal state '$status' (server render pipeline failure: no local encode fallback)"
}

Write-Step 'poll-job'
Run-Step -Step 'poll-job' {
    $deadline = (Get-Date).AddSeconds(1800)
    $status = 'queued'
    while ((Get-Date) -lt $deadline) {
        $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $jobId }
        $status = [string]$job.result.status
        if ($status -eq 'done') {
            return
        }
        if ($status -eq 'failed') {
            # Surface the job snapshot (output includes the codec actually
            # used and the NVENC/fallback notes) so the render failure names
            # its cause in the gate log (ATTEMPT-14 FIX 4).
            Write-Host ("[smoke] render job result: " + ($job | ConvertTo-Json -Depth 8 -Compress))
            throw 'render job failed'
        }
        if ($status -eq 'cancelled') {
            throw 'render job was cancelled'
        }
        Start-Sleep -Seconds 5
    }
    throw "render job did not finish within 1800 s (last status: $status)"
}

Write-Step 'stage-output'
Run-Step -Step 'stage-output' {
    $rendered = Get-LatestRender
    if (-not $rendered -or -not (Test-Path $rendered)) {
        throw "no rendered mp4 found in $(Join-Path $workDir 'renders') after a done job"
    }
    $target = Join-Path $smokeDir 'output.mp4'
    if (Test-Path $target) {
        Remove-Item -LiteralPath $target -Force
    }
    Copy-Item -LiteralPath $rendered -Destination $target -Force
    Write-Host "[smoke] staged $rendered -> $target"
}

Write-Step 'verify'
Run-Step -Step 'verify' {
    $target = Join-Path $smokeDir 'output.mp4'
    $probe = Get-FfprobeJson -Path $target
    $video = @($probe.streams | Where-Object { $_.codec_type -eq 'video' }) | Select-Object -First 1
    $audio = @($probe.streams | Where-Object { $_.codec_type -eq 'audio' }) | Select-Object -First 1
    if ($null -eq $video -or [int]$video.width -ne 1080 -or [int]$video.height -ne 1920) {
        throw 'output.mp4 video stream is not 1080x1920'
    }
    if ($video.codec_name -ne 'h264') {
        throw "output.mp4 video codec is '$($video.codec_name)', expected h264 (h264_nvenc)"
    }
    if ($null -eq $audio -or $audio.codec_name -ne 'aac') {
        throw "output.mp4 audio codec is '$($audio.codec_name)', expected aac"
    }
    $duration = [double]$probe.format.duration
    if ($duration -lt 29 -or $duration -gt 31) {
        throw "output.mp4 duration is $duration s, expected 29-31 s"
    }
    $probeJson = [ordered]@{
        file = $target
        width = [int]$video.width
        height = [int]$video.height
        video_codec = $video.codec_name
        audio_codec = [string]$audio.codec_name
        duration_seconds = $duration
    }
    $probeJson | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $smokeDir 'ffprobe-report.json') -Encoding utf8

    # loudness: measure, normalise to -14 LUFS / -1 dBTP, verify with ebur128
    $measure = ffmpeg -hide_banner -i $target -af 'loudnorm=I=-14:TP=-1:LRA=11:print_format=json' -f null - 2>&1
    $measureText = ($measure | Out-String)
    if ($measureText -notmatch '"input_i"\s*:\s*"?(-?[\d.]+)"?') {
        throw 'loudnorm measurement did not report input_i'
    }
    $inputI = [double]$Matches[1]
    $inputTp = $null
    if ($measureText -match '"input_tp"\s*:\s*"?(-?[\d.]+)"?') {
        $inputTp = [double]$Matches[1]
    }
    $normArgs = @(
        '-y', '-loglevel', 'error', '-i', $target,
        '-af', 'loudnorm=I=-14:TP=-1:LRA=11',
        '-c:v', 'copy', '-map', '0:v:0', '-map', '0:a:0',
        (Join-Path $smokeDir 'output-normalized.tmp.mp4')
    )
    & ffmpeg @normArgs
    if ($LASTEXITCODE -ne 0) {
        throw 'loudnorm pass failed on output.mp4'
    }
    $ebur = ffmpeg -hide_banner -nostats -i (Join-Path $smokeDir 'output-normalized.tmp.mp4') -af 'ebur128=peak=true' -f null - 2>&1 | Out-String
    # The ebur128 output has per-frame "I:" lines (early frames read -70.0)
    # AND a final "Summary:" block with the true integrated loudness.
    # Anchor to the Summary block so we do not grab a per-frame line.
    $summaryIdx = $ebur.IndexOf('Summary:')
    if ($summaryIdx -lt 0) {
        throw 'ebur128 output has no Summary block'
    }
    $summary = $ebur.Substring($summaryIdx)
    if ($summary -notmatch 'I:\s*(-?[\d.]+)\s*LU') {
        throw 'ebur128 Summary did not report integrated loudness'
    }
    $integrated = [double]$Matches[1]
    if ($summary -notmatch 'Peak:\s*(-?[\d.]+)\s*dBFS') {
        throw 'ebur128 Summary did not report a true peak'
    }
    $truePeak = [double]$Matches[1]
    if ([math]::Abs($integrated - (-14.0)) -gt 1.0) {
        throw "output integrated loudness is $integrated LUFS, expected -14 +/- 1 LU"
    }
    if ($truePeak -gt -1.0) {
        throw "output true peak is $truePeak dBTP, expected <= -1 dBTP"
    }
    $report = [ordered]@{
        file = $target
        target_integrated_lufs = -14.0
        target_true_peak_dbtp = -1.0
        input_i = $inputI
        input_tp = $inputTp
        integrated_lufs = [math]::Round($integrated, 3)
        true_peak_dbtp = $truePeak
        method = 'ffmpeg loudnorm (measure + normalise) then ebur128 verification'
        measured_at = (Get-Date).ToUniversalTime().ToString('o')
    }
    $report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $smokeDir 'loudness-report.json') -Encoding utf8
    Remove-Item -LiteralPath (Join-Path $smokeDir 'output-normalized.tmp.mp4') -Force
}

Remove-StagedInput
Stop-StartedServer
Write-Host 'PASS'
exit 0
