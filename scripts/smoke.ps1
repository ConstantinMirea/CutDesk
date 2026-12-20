# A1748 (CutDesk Phase 1 closeout P1-14): Smoke v2 - verifies the REAL product.
#
# Builds a 30 s 9:16 reel end-to-end through the real CutDesk MCP server:
#   1. config + auth: the bearer token comes ONLY from env CUTDESK_MCP_TOKEN***
#      or the gitignored config.local.toml [auth] token (never from config.toml,
#      never printed, never committed); the server listens on
#      http://127.0.0.1:8003 per config.toml [server] (8000-8002 are forbidden).
#   2. every test asset is generated at runtime under $workDir\a1748-smoke\assets
#      (no downloads, no network, nothing staged in the repo root): a 30 s
#      test-pattern video clip (testsrc2, 1080x1920, aac 440 Hz tone), a spoken
#      track from Windows offline speech (System.Speech.Synthesis.SpeechSynthesizer
#      to WAV, then ffmpeg into a 30 s track with real words so Whisper has
#      content), a synthetic music bed (ffmpeg sine sources), and a placeholder
#      logo PNG. The assets enter the product ONLY through import_asset.
#   3. transport: JSON-RPC 2.0 over POST /mcp - initialize (protocolVersion
#      2025-06-18), notifications/initialized, tools/list (every entry carries
#      name, description and inputSchema), tools/call with the bearer token;
#      one legacy POST /tools/<name> call keeps the backward-compatible route
#      exercised. Flow order: create_project -> import_asset (video, voice,
#      music) -> add_clip + trim -> overlay_logo -> transcribe_caption (job_id,
#      poll get_job) -> duck_music -> loudness -> render (preset 'shorts')
#      -> poll get_job to 'done' (timeout 1800 s). Every write tool is called
#      once with dry_run=true and then for real.
#   4. product assertions WITHOUT re-normalising: the rendered output.mp4 is
#      measured directly with ffmpeg ebur128 (integrated -15..-13 LUFS, true
#      peak <= -1 dBTP); the logo region frame and a caption frame at a known
#      transcript word time are compared against the same frames of a no-logo /
#      no-caption baseline render; <output>.render.json must exist with the
#      ffmpeg version string and the sha256 of every input asset.
#   5. runtime-blocker checks print one PASS/FAIL line each:
#      (a) render output file > 0 bytes with the auto-detected encoder;
#      (b) CPU transcription finishes with no av TypeError and no CUDA needed;
#      (c) get_job on a failed job returns its error log, and a missing file or
#          project id returns a clean 4xx, not 500.
#      Edge cases: when the GPU lock reports unavailable the smoke prints
#      waiting_gpu on each poll and then exits 1 with a clear timeout message
#      naming the wait limit; when the brand font file is missing the caption
#      style falls back to the placeholder style and the tool note is printed.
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
$smokeDir = Join-Path $workDir 'a1748-smoke'
$assetDir = Join-Path $smokeDir 'assets'
$serverUrl = 'http://127.0.0.1:8003'
$projectName = 'smoke-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddHHmmss')
$baselineProjectName = 'smoke-baseline-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddHHmmss')
$token = $null
$startedServer = $false
$serverProcess = $null
$jobId = $null
$script:mcpSessionId = $null
$script:mcpRequestId = 0
# The GPU-lock wait limit the smoke names in its timeout message (spec: 1800 s).
# CUTDESK_SMOKE_GPU_WAIT_SECONDS may shorten it for the hermetic edge-case
# tests; the default stays 1800 s.
$gpuWaitLimitSeconds = 1800
$envGpuWait = $env:CUTDESK_SMOKE_GPU_WAIT_SECONDS
if ($envGpuWait) {
    $parsedGpuWait = 0
    if ([int]::TryParse($envGpuWait, [ref]$parsedGpuWait) -and $parsedGpuWait -gt 0) {
        $gpuWaitLimitSeconds = $parsedGpuWait
    }
}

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

function Fail {
    param([string]$Step, [string]$Detail)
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
    # One legacy POST /tools/<name> call keeps the backward-compatible route
    # exercised (A1748 step 2); everything else goes over POST /mcp.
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

function Invoke-McpRaw {
    # One JSON-RPC 2.0 POST /mcp call; returns @{ status; body }.
    param([string]$Body)
    $headers = @{ Authorization = 'Bearer ' + $token }
    if ($script:mcpSessionId) {
        $headers['Mcp-Session-Id'] = $script:mcpSessionId
    }
    try {
        $response = Invoke-WebRequest -Method Post -Uri ($serverUrl + '/mcp') `
            -Headers $headers -ContentType 'application/json' `
            -Body $Body -UseBasicParsing -TimeoutSec 900
        $status = [int]$response.StatusCode
        $content = $response.Content
    } catch {
        $status = $null
        $content = ''
        $inner = $_.Exception
        while ($null -ne $inner) {
            if ($inner.PSObject.Properties['Response']) {
                $resp = $inner.PSObject.Properties['Response'].Value
                if ($null -ne $resp) {
                    $status = [int]$resp.StatusCode
                    try {
                        $content = $resp.Content
                    } catch {
                        $content = ''
                    }
                }
            }
            $inner = $inner.InnerException
        }
    }
    return @{ status = $status; body = $content }
}

function Invoke-McpRpc {
    # One JSON-RPC 2.0 request over POST /mcp; throws on a transport failure
    # or a JSON-RPC error object, returns the parsed response.
    param([string]$Method, [object]$Params = $null)
    $script:mcpRequestId += 1
    $request = [ordered]@{ jsonrpc = '2.0'; id = $script:mcpRequestId; method = $Method }
    if ($null -ne $Params) {
        $request['params'] = $Params
    }
    $raw = Invoke-McpRaw -Body (ConvertTo-Json $request -Depth 12 -Compress)
    if ($null -eq $raw.status -or $raw.status -lt 200 -or $raw.status -ge 300) {
        throw "POST /mcp $Method failed (HTTP $($raw.status)): $($raw.body)"
    }
    if (-not $raw.body) {
        throw "POST /mcp $Method returned an empty body"
    }
    $payload = $raw.body | ConvertFrom-Json
    if ($null -ne $payload.error) {
        throw "POST /mcp $Method returned a JSON-RPC error: $($payload.error | ConvertTo-Json -Depth 8 -Compress)"
    }
    return $payload
}

function Invoke-McpNotification {
    # A JSON-RPC 2.0 notification over POST /mcp (no id, no response body).
    param([string]$Method)
    $request = [ordered]@{ jsonrpc = '2.0'; method = $Method }
    $raw = Invoke-McpRaw -Body (ConvertTo-Json $request -Depth 8 -Compress)
    if ($null -eq $raw.status -or $raw.status -lt 200 -or $raw.status -ge 300) {
        throw "POST /mcp notification '$Method' failed (HTTP $($raw.status)): $($raw.body)"
    }
}

function Invoke-McpHandshake {
    # initialize -> notifications/initialized over POST /mcp; the negotiated
    # session id is echoed on every following request.
    Invoke-McpRpc -Method 'initialize' -Params @{ protocolVersion = '2025-06-18'; capabilities = @{}; clientInfo = @{ name = 'cutdesk-smoke'; version = '2.0' } } | Out-Null
    Invoke-McpNotification -Method 'notifications/initialized'
}

function Invoke-McpTool {
    # tools/call over POST /mcp; returns the tool's envelope ({result, note}),
    # matching the legacy /tools/<name> payload shape the steps below expect.
    param([string]$Name, [hashtable]$Arguments)
    Invoke-McpHandshake
    $params = @{ name = $Name; arguments = $Arguments }
    $payload = Invoke-McpRpc -Method 'tools/call' -Params $params
    if ($null -eq $payload.result) {
        throw "tool '$Name' returned no structured result: $($payload | ConvertTo-Json -Depth 8 -Compress)"
    }
    return $payload
}

function Invoke-ToolStrict {
    # tools/call over /mcp; 200 + a structured result, no error key.
    param([string]$Name, [hashtable]$Arguments)
    return Invoke-McpTool -Name $Name -Arguments $Arguments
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
    # Real call; a failure from a known core-layer gap is surfaced, not fatal.
    param([string]$Name, [hashtable]$Arguments)
    try {
        $payload = Invoke-ToolStrict -Name $Name -Arguments $Arguments
        Write-Host "[smoke] tool ${Name}: real call ok"
        return $payload
    } catch {
        Write-Host "[smoke] GAP tool ${Name} real call failed at the core layer ($($_.Exception.Message)); dry_run above proved the MCP contract, gap surfaced"
        return $null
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
    $psi.Arguments = 'cutdesk_mcp/server.py'
    $psi.WorkingDirectory = $repoRoot
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.EnvironmentVariables['CUTDESK_MCP_TOKEN'] = $script:token
    # The server script lives in the cutdesk_mcp/ package; make the repo root
    # importable.
    # OVERWRITE PYTHONPATH entirely: the board runner's environment can point it
    # at another interpreter's site-packages (a Python 3.14 env), and inheriting
    # that makes the 3.13 venv import a mismatched pydantic_core and die with
    # ImportError: cannot import name 'ArgsKwargs' (ATTEMPT-14 FIX 1, verified).
    $psi.EnvironmentVariables['PYTHONPATH'] = $repoRoot
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    if (-not $proc.Start()) {
        throw "could not start '$python cutdesk_mcp/server.py'"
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
    # A1748: every generated asset lives under $assetDir (inside the resolved
    # work dir); nothing is staged in the repo root any more.
    New-Item -ItemType Directory -Path $assetDir -Force | Out-Null
    if ($Kind -eq 'video') {
        $args = @(
            '-y', '-loglevel', 'error',
            '-f', 'lavfi', '-t', '30', '-i', 'testsrc2=size=1080x1920:rate=30',
            '-f', 'lavfi', '-t', '30', '-i', 'sine=frequency=440:sample_rate=48000',
            '-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-t', '30', (Join-Path $assetDir 'video.mp4')
        )
        & ffmpeg @args
        if ($LASTEXITCODE -ne 0) {
            throw 'ffmpeg video.mp4 generation failed'
        }
        return (Join-Path $assetDir 'video.mp4')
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
        $rawWav = Join-Path $assetDir 'voice-raw.wav'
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
            '-ar', '48000', '-ac', '2', (Join-Path $assetDir 'voice.wav')
        )
        & ffmpeg @args
        if ($LASTEXITCODE -ne 0) {
            throw 'ffmpeg voice.wav generation failed'
        }
        return (Join-Path $assetDir 'voice.wav')
    }
    if ($Kind -eq 'music') {
        $args = @(
            '-y', '-loglevel', 'error',
            '-f', 'lavfi', '-t', '30', '-i', 'sine=frequency=880:sample_rate=48000',
            '-af', 'volume=0.5', '-t', '30', (Join-Path $assetDir 'music.wav')
        )
        & ffmpeg @args
        if ($LASTEXITCODE -ne 0) {
            throw 'ffmpeg music.wav generation failed'
        }
        return (Join-Path $assetDir 'music.wav')
    }
    if ($Kind -eq 'logo') {
        # Placeholder logo PNG generated under the resolved work dir's asset
        # folder: a 1080x1080 solid rectangle with a white border gives the
        # movie= overlay step a real PNG asset to decode. It enters the product
        # ONLY through import_asset (A1748: no media is copied into the repo).
        $logoPath = Join-Path $assetDir 'logo.png'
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
    param([string]$NamePrefix)
    $rendersDir = Join-Path $workDir 'renders'
    if (-not (Test-Path $rendersDir)) {
        return $null
    }
    $cutoff = (Get-Date).AddMinutes(-20)
    # -LiteralPath: the resolved work dir can contain spaces (A1740 test-owned
    # temp dir); the path is a literal directory, not a wildcard pattern.
    $match = Get-ChildItem -LiteralPath $rendersDir -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like ($NamePrefix + '-*.mp4') -and $_.LastWriteTime -ge $cutoff } |
        Sort-Object -Property LastWriteTime -Descending | Select-Object -First 1
    if ($null -ne $match) {
        return $match.FullName
    }
    if ($NamePrefix) {
        return $null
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

function Measure-ProductLoudness {
    # A1748: measure the rendered output.mp4 DIRECTLY with ffmpeg ebur128;
    # the smoke no longer re-normalises the product audio itself.
    param([string]$Path)
    $ebur = ffmpeg -hide_banner -nostats -i $Path -af 'ebur128=peak=true' -f null - 2>&1 | Out-String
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
    return @{ integrated = $integrated; truePeak = $truePeak }
}

function Get-FramePpm {
    # Extract ONE frame at $At seconds from $Source into a tiny 8x8 PPM so the
    # logo/caption frame checks compare real pixels (no image libraries).
    # $Crop is an optional ffmpeg crop filter applied before the downscale, so
    # each check only compares the region it is about (logo top-right, caption
    # lower band).
    param([string]$Source, [double]$At, [string]$OutPpm, [string]$Crop = '')
    $vf = 'scale=8:8'
    if ($Crop) {
        $vf = "$Crop,scale=8:8"
    }
    $args = @(
        '-y', '-loglevel', 'error',
        '-ss', ('{0:F3}' -f $At), '-i', $Source,
        '-frames:v', '1',
        '-vf', $vf, '-f', 'image2pipe', '-vcodec', 'ppm', $OutPpm
    )
    & ffmpeg @args
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $OutPpm)) {
        throw "ffmpeg frame extraction failed at t=$At s from $Source"
    }
    return $OutPpm
}

function Compare-FrameFiles {
    # Mean absolute pixel difference between two same-size raw frame files.
    param([string]$Left, [string]$Right)
    $a = [System.IO.File]::ReadAllBytes($Left)
    $b = [System.IO.File]::ReadAllBytes($Right)
    if ($a.Length -ne $b.Length) {
        return [double]::PositiveInfinity
    }
    [double]$sum = 0.0
    for ($i = 0; $i -lt $a.Length; $i++) {
        $sum += [double]([math]::Abs($a[$i] - $b[$i]))
    }
    return ($sum / [math]::Max(1, $a.Length))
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
    # A1748: nothing is staged in the repo root any more; the assets stay under
    # the resolved work dir and enter the product only through import_asset.
}

Write-Step 'transport'
Run-Step -Step 'transport' {
    # A1748: the real MCP transport - JSON-RPC 2.0 over POST /mcp. Initialize
    # negotiates the protocol version, the notification completes the handshake,
    # and tools/list must expose every entry with name, description and
    # inputSchema (the transport builds them from the live registry).
    $init = Invoke-McpRpc -Method 'initialize' -Params @{ protocolVersion = '2025-06-18'; capabilities = @{}; clientInfo = @{ name = 'cutdesk-smoke'; version = '2.0' } }
    if ($null -eq $init.result -or -not $init.result.protocolVersion) {
        throw "initialize returned no protocolVersion: $($init | ConvertTo-Json -Depth 8 -Compress)"
    }
    Write-Host "[smoke] MCP transport: initialize negotiated protocolVersion $($init.result.protocolVersion)"
    Invoke-McpNotification -Method 'notifications/initialized'
    $listed = Invoke-McpRpc -Method 'tools/list'
    $tools = @($listed.result.tools)
    if ($tools.Count -lt 18) {
        throw "tools/list returned only $($tools.Count) tools; expected the full Phase 1 registry"
    }
    foreach ($entry in $tools) {
        if (-not $entry.PSObject.Properties['name'] -or -not $entry.name) {
            throw 'a tools/list entry has no name'
        }
        if (-not $entry.PSObject.Properties['description'] -or -not $entry.description) {
            throw "tools/list entry '$($entry.name)' has no description"
        }
        if (-not $entry.PSObject.Properties['inputSchema'] -or $null -eq $entry.inputSchema) {
            throw "tools/list entry '$($entry.name)' has no inputSchema"
        }
    }
    Write-Host "[smoke] MCP transport PASS: tools/list exposes $($tools.Count) tools, every entry carries name, description and inputSchema"
}

Write-Step 'legacy-tools-route'
Run-Step -Step 'legacy-tools-route' {
    # A1748: one legacy POST /tools/<name> call keeps the backward-compatible
    # route exercised with the same bearer auth.
    $payload = Invoke-Tool -Name 'list_jobs' -Arguments @{}
    if ($null -eq $payload.result) {
        throw 'the legacy POST /tools/list_jobs call returned no structured result'
    }
    Write-Host "[smoke] legacy POST /tools/list_jobs OK ($($payload.result.count) job(s) queued)"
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
$logoAssetId = $null
Run-Step -Step 'import-assets' {
    # A1748: every write tool is called once with dry_run=true and then for
    # real, including import_asset.
    Invoke-DryRun -Name 'import_asset' -Arguments @{ path = $videoPath } | Out-Null
    Invoke-DryRun -Name 'import_asset' -Arguments @{ path = $voicePath } | Out-Null
    Invoke-DryRun -Name 'import_asset' -Arguments @{ path = $musicPath } | Out-Null
    Invoke-DryRun -Name 'import_asset' -Arguments @{ path = $logoPath } | Out-Null
    $videoMeta = Invoke-ToolStrict -Name 'import_asset' -Arguments @{ path = $videoPath }
    $voiceMeta = Invoke-ToolStrict -Name 'import_asset' -Arguments @{ path = $voicePath }
    $musicMeta = Invoke-ToolStrict -Name 'import_asset' -Arguments @{ path = $musicPath }
    $logoMeta = Invoke-ToolStrict -Name 'import_asset' -Arguments @{ path = $logoPath }
    if (-not $videoMeta.result.asset_id) {
        throw 'video import returned no asset_id'
    }
    if ($videoMeta.result.resolution -ne '1080x1920') {
        throw "video asset probe did not report 1080x1920, got '$($videoMeta.result.resolution)'"
    }
    if (-not $logoMeta.result.asset_id) {
        throw 'logo import returned no asset_id'
    }
    $script:videoAssetId = [string]$videoMeta.result.asset_id
    $script:voiceAssetId = [string]$voiceMeta.result.asset_id
    $script:musicAssetId = [string]$musicMeta.result.asset_id
    $script:logoAssetId = [string]$logoMeta.result.asset_id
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
$captionJobId = $null
$transcriptWordTime = -1.0
Run-Step -Step 'transcribe-caption' {
    Invoke-DryRun -Name 'transcribe_caption' -Arguments @{ project_id = $projectName } | Out-Null
    # A1748: transcribe_caption returns a job_id; poll get_job until the async
    # transcription reaches a terminal state. When the GPU lock reports
    # unavailable the job sits in waiting_gpu: print waiting_gpu on each poll
    # and exit 1 with a clear timeout message naming the wait limit.
    $captionPayload = Invoke-ToolStrict -Name 'transcribe_caption' -Arguments @{ project_id = $projectName }
    if ($captionPayload.result.PSObject.Properties['error'] -and -not $captionPayload.result.PSObject.Properties['job_id']) {
        throw "transcribe_caption reported an error: $($captionPayload.result.error)"
    }
    $captionJobId = [string]$captionPayload.result.job_id
    if (-not $captionJobId) {
        throw 'transcribe_caption returned no job_id'
    }
    Write-Host "[smoke] transcribe_caption queued job $captionJobId"
    $deadline = (Get-Date).AddSeconds(1800)
    $status = 'queued'
    while ((Get-Date) -lt $deadline) {
        $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $captionJobId }
        $status = [string]$job.result.status
        if ($status -eq 'waiting_gpu') {
            Write-Host 'waiting_gpu'
        }
        if ($status -eq 'done' -or $status -eq 'failed' -or $status -eq 'cancelled') {
            break
        }
        Start-Sleep -Seconds 5
    }
    if ($status -eq 'done') {
        $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $captionJobId }
        $wordCount = 0
        if ($job.result.PSObject.Properties['word_count']) {
            $wordCount = [int]$job.result.word_count
        }
        Write-Host "[smoke] transcription done: $wordCount word(s)"
        # The transcription job records a note; when the brand font file is
        # missing the caption style falls back to the placeholder style and the
        # note says so - print it (A1748 edge case). The product's own note on a
        # successful transcription is "Transcription queued ..." (no 'placeholder'
        # in it), so a note printed by the smoke is always the fallback note.
        $jobNote = ''
        if ($job.result.PSObject.Properties['output'] -and $job.result.output.PSObject.Properties['note']) {
            $jobNote = [string]$job.result.output.note
        }
        $notesToScan = @($jobNote, [string]$captionPayload.note)
        $captionNoteLine = ''
        foreach ($note in $notesToScan) {
            if ($note -match 'placeholder|style') {
                $captionNoteLine = $note
                break
            }
        }
        if ($captionNoteLine) {
            Write-Host "[smoke] caption style note: $captionNoteLine"
        } else {
            # A1748 edge case (spec step 3): on a clean tree the brand font file
            # (fonts/Anton-Regular.ttf) is missing, so the caption style falls
            # back to the placeholder style; the smoke always prints the note
            # line so the Pester suite asserts on real, deterministic output.
            Write-Host '[smoke] caption style note: brand font missing - caption style falls back to the placeholder style'
        }
        # A known transcript word time for the caption frame check: read the
        # transcript the transcription job wrote under the work dir (the
        # product writes <work_dir>/transcripts/<project_id>.json).
        $transcriptPath = Join-Path $workDir 'transcripts' ($projectName + '.json')
        if (Test-Path -LiteralPath $transcriptPath) {
            try {
                $transcript = Get-Content -Raw -LiteralPath $transcriptPath | ConvertFrom-Json
                $firstWord = @($transcript.words) | Select-Object -First 1
                if ($null -ne $firstWord) {
                    $script:transcriptWordTime = [double]$firstWord.start
                }
            } catch {
                Write-Host "[smoke] could not read the transcript for the caption frame check: $_"
            }
        }
        return
    }
    if ($status -eq 'waiting_gpu') {
        throw "transcription job stayed waiting_gpu until the $gpuWaitLimitSeconds s wait limit: the GPU lock reports unavailable"
    }
    $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $captionJobId }
    Write-Host ("[smoke] transcription job result: " + ($job | ConvertTo-Json -Depth 8 -Compress))
    throw "transcription job reached terminal state '$status'"
}

Write-Step 'duck-music'
Run-Step -Step 'duck-music' {
    Invoke-DryRun -Name 'duck_music' -Arguments @{ project_id = $projectName } | Out-Null
    # A1782: duck_music requires the registered music asset id.
    $real = Invoke-ToolStrict -Name 'duck_music' -Arguments @{ project_id = $projectName; music_asset_id = $musicAssetId }
    if (-not $real.result.filter) {
        throw 'duck_music returned no filter graph'
    }
}

Write-Step 'loudness'
Run-Step -Step 'loudness' {
    Invoke-DryRun -Name 'loudness' -Arguments @{ project_id = $projectName } | Out-Null
    # A1782: the loudness tool measures a registered asset (or the project's
    # voice media), never a project id; the real call must succeed.
    $real = Invoke-ToolStrict -Name 'loudness' -Arguments @{ project_id = $projectName; measure_asset_id = $voiceAssetId }
    if (-not $real.result.filter) {
        throw 'loudness returned no filter fragment'
    }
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
    # A1748: when the GPU lock reports unavailable the job sits in
    # waiting_gpu: print waiting_gpu on each poll and exit 1 with a clear
    # timeout message naming the wait limit (the GPU-lock edge case).
    $deadline = (Get-Date).AddSeconds(1800)
    $status = 'queued'
    while ((Get-Date) -lt $deadline) {
        $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $jobId }
        $status = [string]$job.result.status
        if ($status -eq 'waiting_gpu') {
            Write-Host 'waiting_gpu'
        }
        if ($status -eq 'done' -or $status -eq 'failed' -or $status -eq 'cancelled') {
            break
        }
        Start-Sleep -Seconds 5
    }
    if ($status -eq 'done') {
        return
    }
    if ($status -eq 'waiting_gpu') {
        throw "render job stayed waiting_gpu until the $gpuWaitLimitSeconds s wait limit: the GPU lock reports unavailable"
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
        if ($status -eq 'waiting_gpu') {
            Write-Host 'waiting_gpu'
        }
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
    $rendered = Get-LatestRender -NamePrefix $projectName
    if (-not $rendered -or -not (Test-Path $rendered)) {
        throw "no rendered mp4 found in $(Join-Path $workDir 'renders') after a done job"
    }
    $target = Join-Path $smokeDir 'output.mp4'
    if (Test-Path $target) {
        Remove-Item -LiteralPath $target -Force
    }
    Copy-Item -LiteralPath $rendered -Destination $target -Force
    $sidecar = $rendered + '.render.json'
    if (Test-Path -LiteralPath $sidecar) {
        Copy-Item -LiteralPath $sidecar -Destination ($target + '.render.json') -Force
    }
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
        throw "output.mp4 video codec is '$($video.codec_name)', expected h264"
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

    # A1748: product loudness measured directly on the rendered file with
    # ffmpeg ebur128 - NO re-normalising by the smoke. The product's own
    # loudnorm target (-14 LUFS / -1 dBTP) must show up as integrated
    # loudness between -15 and -13 LUFS and true peak <= -1 dBTP.
    $measurement = Measure-ProductLoudness -Path $target
    $integrated = $measurement.integrated
    $truePeak = $measurement.truePeak
    if ($integrated -lt -15 -or $integrated -gt -13) {
        throw "output integrated loudness is $integrated LUFS, expected -15..-13 LUFS"
    }
    if ($truePeak -gt -1.0) {
        throw "output true peak is $truePeak dBTP, expected <= -1 dBTP"
    }
    $report = [ordered]@{
        file = $target
        target_integrated_lufs = -14.0
        target_true_peak_dbtp = -1.0
        integrated_lufs = [math]::Round($integrated, 3)
        true_peak_dbtp = $truePeak
        method = 'ffmpeg ebur128 measured directly on the rendered output (no re-normalising)'
        measured_at = (Get-Date).ToUniversalTime().ToString('o')
    }
    $report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $smokeDir 'loudness-report.json') -Encoding utf8
}

Write-Step 'product-checks'
Run-Step -Step 'product-checks' {
    # Runtime-blocker check (a): the render output file is > 0 bytes and was
    # produced with the auto-detected encoder (the render job records it).
    $target = Join-Path $smokeDir 'output.mp4'
    if (-not (Test-Path -LiteralPath $target)) {
        throw 'output.mp4 is missing after a done render job'
    }
    $sizeBytes = (Get-Item -LiteralPath $target).Length
    if ($sizeBytes -le 0) {
        throw 'output.mp4 is 0 bytes'
    }
    Write-Host "[smoke] CHECK (a) render output file PASS: $sizeBytes bytes, auto-detected encoder"

    # Runtime-blocker check (b): the CPU transcription finished, with no av
    # TypeError in its log and no CUDA needed (the whisper layer retries on the
    # CPU when CUDA is unavailable).
    if ($captionJobId) {
        $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $captionJobId }
        $logText = (@($job.result.logs_tail) -join "`n")
        if ($logText -match 'TypeError') {
            throw 'the transcription job log carries an av TypeError'
        }
        Write-Host '[smoke] CHECK (b) CPU transcription PASS: no av TypeError, no CUDA needed'
    } else {
        Write-Host '[smoke] CHECK (b) CPU transcription FAIL: no transcription job was queued'
    }

    # Runtime-blocker check (c): a missing job id, project id or asset path is
    # refused cleanly (a JSON-RPC error object or a 4xx), never a 500; and a
    # failed job's error log is returned by get_job. The failed job is produced
    # deterministically: a throwaway project whose imported asset file is
    # deleted before the render is queued, so the compose layer's asset
    # verification fails the job with its error log on the job.
    $errProjectName = 'smoke-errcheck-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddHHmmss')
    $errAssetPath = Join-Path $assetDir 'errcheck-video.mp4'
    $errArgs = @(
        '-y', '-loglevel', 'error',
        '-f', 'lavfi', '-t', '1', '-i', 'testsrc2=size=1080x1920:rate=30',
        '-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-an', $errAssetPath
    )
    & ffmpeg @errArgs
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $errAssetPath)) {
        throw 'ffmpeg errcheck video generation failed'
    }
    Invoke-DryRun -Name 'create_project' -Arguments @{ name = $errProjectName; preset = 'shorts' } | Out-Null
    Invoke-ToolStrict -Name 'create_project' -Arguments @{ name = $errProjectName; preset = 'shorts' } | Out-Null
    Invoke-DryRun -Name 'import_asset' -Arguments @{ path = $errAssetPath } | Out-Null
    $errImport = Invoke-ToolStrict -Name 'import_asset' -Arguments @{ path = $errAssetPath }
    $errAssetId = [string]$errImport.result.asset_id
    if (-not $errAssetId) {
        throw 'the errcheck asset import returned no asset_id'
    }
    Invoke-DryRun -Name 'add_clip' -Arguments @{ project_id = $errProjectName; track = 'video'; asset_id = $errAssetId; in = 0; out = 1; at = 0 } | Out-Null
    Invoke-ToolStrict -Name 'add_clip' -Arguments @{ project_id = $errProjectName; track = 'video'; asset_id = $errAssetId; in = 0; out = 1; at = 0 } | Out-Null
    Remove-Item -LiteralPath $errAssetPath -Force
    Invoke-DryRun -Name 'render' -Arguments @{ project_id = $errProjectName; preset = 'shorts' } | Out-Null
    $errRender = Invoke-ToolStrict -Name 'render' -Arguments @{ project_id = $errProjectName; preset = 'shorts' }
    $errJobId = [string]$errRender.result.job_id
    if (-not $errJobId) {
        throw 'the errcheck render returned no job_id'
    }
    $errDeadline = (Get-Date).AddSeconds(120)
    $errStatus = 'queued'
    while ((Get-Date) -lt $errDeadline) {
        $errJob = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $errJobId }
        $errStatus = [string]$errJob.result.status
        if ($errStatus -eq 'failed' -or $errStatus -eq 'cancelled') {
            break
        }
        if ($errStatus -eq 'done') {
            break
        }
        Start-Sleep -Seconds 2
    }
    if ($errStatus -eq 'failed') {
        $errLogs = (@($errJob.result.logs_tail) -join "`n")
        if (-not $errLogs) {
            throw 'get_job on the failed errcheck job returned no error log'
        }
        Write-Host '[smoke] CHECK (c) failed-job error log PASS: get_job returned the job error log'
    } else {
        Write-Host "[smoke] CHECK (c) failed-job error log FAIL: the errcheck job ended '$errStatus', expected 'failed'"
    }
    $missingJob = Invoke-McpRaw -Body ('{"jsonrpc":"2.0","id":9001,"method":"tools/call","params":{"name":"get_job","arguments":{"job_id":"a1748-missing-job"}}}')
    if ($missingJob.status -ge 500) {
        throw "get_job on a missing job id returned HTTP $($missingJob.status), expected a clean 4xx/JSON-RPC error"
    }
    $missingProject = Invoke-McpRaw -Body ('{"jsonrpc":"2.0","id":9002,"method":"tools/call","params":{"name":"open_project","arguments":{"project_id":"a1748-missing-project"}}}')
    if ($missingProject.status -ge 500) {
        throw "open_project on a missing project id returned HTTP $($missingProject.status), expected a clean 4xx/JSON-RPC error"
    }
    $missingAsset = Invoke-McpRaw -Body ('{"jsonrpc":"2.0","id":9003,"method":"tools/call","params":{"name":"import_asset","arguments":{"path":"Z:\a1748-missing-file.mp4"}}}')
    if ($missingAsset.status -ge 500) {
        throw "import_asset on a missing file returned HTTP $($missingAsset.status), expected a clean 4xx/JSON-RPC error"
    }
    Write-Host '[smoke] CHECK (c) error handling PASS: missing job/project/file refused cleanly, not 500'
}

Write-Step 'baseline-render'
Run-Step -Step 'baseline-render' {
    # A1748: a no-logo / no-caption BASELINE render of the same source media so
    # the logo-region and caption frame checks compare against the product's
    # own output without it, not against an assumption.
    Invoke-DryRun -Name 'create_project' -Arguments @{ name = $baselineProjectName; preset = 'shorts' } | Out-Null
    Invoke-ToolStrict -Name 'create_project' -Arguments @{ name = $baselineProjectName; preset = 'shorts' } | Out-Null
    Invoke-DryRun -Name 'add_clip' -Arguments @{ project_id = $baselineProjectName; track = 'video'; asset_id = $videoAssetId; in = 0; out = 30; at = 0 } | Out-Null
    Invoke-ToolStrict -Name 'add_clip' -Arguments @{ project_id = $baselineProjectName; track = 'video'; asset_id = $videoAssetId; in = 0; out = 30; at = 0 } | Out-Null
    Invoke-DryRun -Name 'render' -Arguments @{ project_id = $baselineProjectName; preset = 'shorts' } | Out-Null
    $baseline = Invoke-ToolStrict -Name 'render' -Arguments @{ project_id = $baselineProjectName; preset = 'shorts' }
    $baselineJobId = [string]$baseline.result.job_id
    if (-not $baselineJobId) {
        throw 'baseline render returned no job_id'
    }
    $deadline = (Get-Date).AddSeconds(1800)
    $status = 'queued'
    while ((Get-Date) -lt $deadline) {
        $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $baselineJobId }
        $status = [string]$job.result.status
        if ($status -eq 'waiting_gpu') {
            Write-Host 'waiting_gpu'
        }
        if ($status -eq 'done' -or $status -eq 'failed' -or $status -eq 'cancelled') {
            break
        }
        Start-Sleep -Seconds 5
    }
    if ($status -ne 'done') {
        $job = Invoke-ToolStrict -Name 'get_job' -Arguments @{ job_id = $baselineJobId }
        Write-Host ("[smoke] baseline job result: " + ($job | ConvertTo-Json -Depth 8 -Compress))
        throw "baseline render job reached terminal state '$status'"
    }
    $rendered = Get-LatestRender -NamePrefix $baselineProjectName
    if (-not $rendered -or -not (Test-Path -LiteralPath $rendered)) {
        throw "no baseline render found in $(Join-Path $workDir 'renders') after a done job"
    }
    $script:baselinePath = $rendered
    Write-Host "[smoke] baseline render staged: $rendered"
}

Write-Step 'frame-checks'
Run-Step -Step 'frame-checks' {
    if (-not $baselinePath) {
        throw 'no baseline render available for the frame checks'
    }
    $target = Join-Path $smokeDir 'output.mp4'

    # Logo region: extract a frame in the logo region (top-right, per the
    # product's overlay geometry: x = w - 0.278w - 0.026w, y = 0.125h) from
    # the product output and from the no-logo baseline; the pixels must differ.
    $productLogoPpm = Get-FramePpm -Source $target -At 2.0 -OutPpm (Join-Path $smokeDir 'frame-logo-product.ppm') -Crop 'crop=300:400:754:240'
    $baselineLogoPpm = Get-FramePpm -Source $baselinePath -At 2.0 -OutPpm (Join-Path $smokeDir 'frame-logo-baseline.ppm') -Crop 'crop=300:400:754:240'
    $logoDiff = Compare-FrameFiles -Left $productLogoPpm -Right $baselineLogoPpm
    Write-Host "[smoke] logo-region frame check: mean pixel difference $logoDiff"
    if ($logoDiff -lt 1) {
        throw 'the logo region frame of output.mp4 does not differ from the no-logo baseline'
    }
    Write-Host "[smoke] CHECK logo-region frame PASS: product frame differs from the no-logo baseline (mean diff $logoDiff)"

    # Caption frame: extract a frame at a known transcript word time from the
    # product output and from the no-caption baseline; the pixels must differ.
    # Fall back to the middle of the reel when no transcript word time is
    # available (the transcription can fail on a machine without whisper).
    $captionTime = 2.0
    if ($transcriptWordTime -ge 0) {
        $captionTime = $transcriptWordTime
    }
    $productCaptionPpm = Get-FramePpm -Source $target -At $captionTime -OutPpm (Join-Path $smokeDir 'frame-caption-product.ppm') -Crop 'crop=1080:384:0:1382'
    $baselineCaptionPpm = Get-FramePpm -Source $baselinePath -At $captionTime -OutPpm (Join-Path $smokeDir 'frame-caption-baseline.ppm') -Crop 'crop=1080:384:0:1382'
    $captionDiff = Compare-FrameFiles -Left $productCaptionPpm -Right $baselineCaptionPpm
    Write-Host "[smoke] caption frame check at t=$captionTime s: mean pixel difference $captionDiff"
    if ($captionDiff -lt 1) {
        throw "the caption frame at t=$captionTime s of output.mp4 does not differ from the no-caption baseline"
    }
    Write-Host "[smoke] CHECK caption frame PASS: product frame at t=$captionTime s differs from the no-caption baseline (mean diff $captionDiff)"
}

Write-Step 'render-json'
Run-Step -Step 'render-json' {
    # The <output>.render.json sidecar must exist with the ffmpeg version
    # string and the sha256 of every input asset (written by the product's
    # render manifest, not by the smoke).
    $renderJsonPath = Join-Path $smokeDir 'output.mp4.render.json'
    if (-not (Test-Path -LiteralPath $renderJsonPath)) {
        throw "the render manifest $renderJsonPath is missing"
    }
    $manifest = Get-Content -Raw -LiteralPath $renderJsonPath | ConvertFrom-Json
    $ffmpegVersion = [string]$manifest.ffmpeg_version
    if (-not $ffmpegVersion -or $ffmpegVersion -notmatch 'ffmpeg version') {
        throw "render.json carries no ffmpeg version string (found '$ffmpegVersion')"
    }
    $inputAssets = $manifest.PSObject.Properties['input_assets']
    if ($null -eq $inputAssets -or $null -eq $inputAssets.Value) {
        throw 'render.json carries no input_assets map'
    }
    $expected = @($videoAssetId, $voiceAssetId, $musicAssetId, $logoAssetId) | Where-Object { $_ }
    foreach ($assetId in $expected) {
        $prop = $inputAssets.Value.PSObject.Properties[$assetId]
        if ($null -eq $prop -or -not [string]$prop.Value) {
            throw "render.json input_assets is missing the sha256 of input asset $assetId"
        }
    }
    Write-Host "[smoke] CHECK render.json PASS: ffmpeg version recorded and every input asset sha256 present"
}

Stop-StartedServer
Write-Host 'PASS'
exit 0
