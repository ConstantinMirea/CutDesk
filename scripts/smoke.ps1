<# A1689: CutDesk Phase 1 end-to-end smoke test (thin slice, job 1h).

Drives the real MCP server (mcp/server.py, mcp/tools.py) over HTTP with the
bearer token and exercises the full thin end-to-end slice:

  create_project -> import_asset (clip + spoken) -> add_clip / trim ->
  overlay_logo -> transcribe_caption (faster-whisper burn-in) -> duck_music ->
  loudness (-14 LUFS integrated / -1 dBTP true peak) ->
  render (9:16 1080x1920 H.264 NVENC, mp4/aac) -> poll get_job.

Every test asset is generated at runtime under D:/Dev/cutdesk-work/a1689-smoke\
(no downloads, no network): spoken track from Windows offline speech, a synthetic
music bed, a test-pattern video clip, and a placeholder logo PNG.

Prints PASS and exits 0 only when every check passes; otherwise prints the failing
step name and exits 1. The bearer token is read only from env CUTDESK_MCP_TOKEN or
the gitignored config.local.toml [auth]; it is never printed.
#>

[CmdletBinding()]
param(
  [string] $WorkDir = 'D:/Dev/cutdesk-work/a1689-smoke',
  [string] $RepoRoot
)

$ErrorActionPreference = 'Stop'
$script:stepName = 'setup'
$script:serverProc = $null
$script:serverStderr = Join-Path $WorkDir 'mcp-server.stderr.log'
# Token (env or config.local.toml) is passed to the child server process via the
# environment only and is never written to any log or file.
$Token = $env:CUTDESK_MCP_TOKEN

function step([string]$name) {
  $script:stepName = $name
  Write-Host ('[smoke] ' + $name)
}

function fail([string]$name, [string]$detail) {
  $script:stepName = $name
  Write-Host ('FAIL: ' + $name)
  Write-Host ('  ' + ($detail | Out-String))
  exit 1
}

function Get-Config([string]$path, [string]$section, [string]$key, [string]$default) {
  if (-not (Test-Path -LiteralPath $path)) { return $default }
  $text = Get-Content -Raw -LiteralPath $path
  if ($null -eq $text) { return $default }
  $qp = '(?s)\[' + [regex]::Escape($section) + '\][\s\S]*?' + [regex]::Escape($key) + '\s*=\s*"(?P<v>[^"]*)"'
  $m = [regex]::Match($text, $qp)
  if ($m.Success) { return $m.Groups['v'].Value }
  $np = '(?s)\[' + [regex]::Escape($section) + '\][\s\S]*?' + [regex]::Escape($key) + '\s*=\s*(?P<v>\d+)'
  $m2 = [regex]::Match($text, $np)
  if ($m2.Success) { return $m2.Groups['v'].Value }
  return $default
}

function Resolve-Python() {
  $candidates = @()
  if ($RepoRoot) {
    $candidates += Join-Path $RepoRoot '.venv/Scripts/python.exe'
    $candidates += Join-Path $RepoRoot '.venv/bin/python'
  }
  $cmd = Get-Command python -ErrorAction SilentlyContinue
  if ($cmd) { $candidates += $cmd.Source }
  foreach ($c in $candidates) {
    if ($c -and (Test-Path -LiteralPath $c)) { return $c }
  }
  return $null
}

function Test-Port([string]$port) {
  return -not ([int]$port -ge 8000 -and [int]$port -le 8002)
}

function Invoke-Ffmpeg([string[]]$args) {
  $log = Join-Path $WorkDir 'ffmpeg-err.log'
  $p = Start-Process -FilePath 'ffmpeg' -ArgumentList $args -NoNewWindow -Wait -PassThru -RedirectStandardError $log
  if ($p.ExitCode -ne 0) {
    $err = ''
    if (Test-Path -LiteralPath $log) { $err = (Get-Content -Raw -LiteralPath $log) }
    throw ('ffmpeg exited ' + $p.ExitCode + ': ' + $err)
  }
}

function Invoke-Mcp([string]$name, [object]$args) {
  $url = 'http://127.0.0.1:' + $Port + '/tools/' + $name
  $headers = @{ Authorization = 'Bearer ' + $Token }
  $body = $args | ConvertTo-Json -Depth 12 -Compress
  try {
    $r = Invoke-WebRequest -Uri $url -Method Post -Body $body -Headers $headers -ContentType 'application/json' -SkipHttpErrorCheck -TimeoutSec 120
  } catch {
    throw ('POST ' + $name + ' failed: ' + $_.Exception.Message)
  }
  if ($r.StatusCode -ge 400) {
    throw ('tool ' + $name + ' returned HTTP ' + $r.StatusCode + ': ' + $r.Content)
  }
  try { return ($r.Content | ConvertFrom-Json) }
  catch { throw ('tool ' + $name + ' returned non-JSON body: ' + $r.Content) }
}

function Invoke-Health([string]$timeoutSec = '90') {
  $url = 'http://127.0.0.1:' + $Port + '/health'
  $deadline = (Get-Date).AddSeconds([double]$timeoutSec)
  while ((Get-Date) -lt $deadline) {
    try {
      $r = Invoke-WebRequest -Uri $url -Method Get -SkipHttpErrorCheck -TimeoutSec 5
      if ($r.StatusCode -eq 200) { return $true }
    } catch {}
    Start-Sleep -Milliseconds 500
  }
  return $false
}

function Start-Server([string]$py) {
  $env:CUTDESK_MCP_TOKEN = $Token
  if (Test-Path -LiteralPath $script:serverStderr) { Remove-Item -LiteralPath $script:serverStderr -Force -ErrorAction SilentlyContinue }
  $p = Start-Process -FilePath $py -ArgumentList @('-m', 'uvicorn', 'mcp.server:app', '--host', '127.0.0.1', '--port', $Port, '--log-level', 'warning') -WorkingDirectory $RepoRoot -NoNewWindow -PassThru -RedirectStandardError $script:serverStderr
  $script:serverProc = $p
}

function Stop-Server() {
  if ($null -ne $script:serverProc) {
    $p = $script:serverProc
    try { if (-not $p.HasExited) { $p.Kill() }; $p.WaitForExit() | Out-Null } catch {}
    $script:serverProc = $null
  }
}

function Copy-Output([string]$src, [string]$dst) {
  if (-not (Test-Path -LiteralPath $src)) { throw 'render output not found: ' + $src }
  Copy-Item -LiteralPath $src -Destination $dst -Force
}

function Get-Loudness([string]$file) {
  $log = Join-Path $WorkDir 'loudnorm-measure.log'
  if (Test-Path -LiteralPath $log) { Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue }
  $p = Start-Process -FilePath 'ffmpeg' -NoNewWindow -Wait -PassThru -ArgumentList @('-hide_banner', '-nostats', '-i', $file, '-af', 'loudnorm=I=-14:TP=-1:LRA=11:print_format=json', '-f', 'null', '-') -RedirectStandardError $log
  $text = ''
  if (Test-Path -LiteralPath $log) { $text = Get-Content -Raw -LiteralPath $log }
  $m = [regex]::Match($text, '\{\s*"input_i".*?\}', [System.Text.RegularExpressions.RegexOptions]::Singleline)
  if (-not $m.Success) { throw 'could not parse loudnorm JSON from ffmpeg output' }
  $j = $m.Value | ConvertFrom-Json
  if ($null -eq $j.input_i -or $null -eq $j.input_tp) { throw 'loudnorm JSON missing input_i/input_tp' }
  return [pscustomobject]@{ input_i = [double]$j.input_i; input_tp = [double]$j.input_tp }
}

try {
  # ---- 1. Config and auth --------------------------------------------------
  step 'config-auth'
  $RepoRoot = if ($RepoRoot) { $RepoRoot } else { Split-Path -Parent -Parent $PSScriptRoot }
  $ConfigToml = Join-Path $RepoRoot 'config.toml'
  if (-not (Test-Path -LiteralPath $ConfigToml)) { fail 'config-auth' ('config.toml not found at ' + $ConfigToml) }
  $Port = Get-Config $ConfigToml 'server' 'port' '8003'
  $Bind = Get-Config $ConfigToml 'server' 'bind' 'localhost'
  if (-not (Test-Port $Port)) { fail 'config-auth' ('port ' + $Port + ' is forbidden (8000-8002); only 8003+ is allowed') }
  if (-not $Token) {
    $ConfigLocal = Join-Path $RepoRoot 'config.local.toml'
    if (Test-Path -LiteralPath $ConfigLocal) {
      $localToken = Get-Config $ConfigLocal 'auth' 'token' ''
      if ($localToken) { $Token = $localToken }
    }
  }
  if (-not $Token) { fail 'config-auth' 'no bearer token configured (env CUTDESK_MCP_TOKEN or config.local.toml [auth] token)' }

  # ---- 2. Workspace and assets (no downloads) ------------------------------
  step 'assets'
  $OutFile = Join-Path $WorkDir 'output.mp4'
  $ReportFile = Join-Path $WorkDir 'loudness-report.json'
  $SpokenWav = Join-Path $WorkDir 'spoken.wav'
  $SpokenM4a = Join-Path $WorkDir 'spoken.m4a'
  $MusicM4a = Join-Path $WorkDir 'music.m4a'
  $ClipMp4 = Join-Path $WorkDir 'clip.mp4'
  $LogoPng = Join-Path $WorkDir 'logo.png'
  $SpokenText = 'Good morning. Welcome to CutDesk. This is a locally generated test narration. We are editing a vertical short reel. Every edit is versioned and re-renderable. Captions are burned in with word level timestamps. Music ducks under the voice. The final loudness is normalised to negative fourteen lufs integrated.'
  try { if (Test-Path -LiteralPath $WorkDir) { Remove-Item -LiteralPath $WorkDir -Recurse -Force } } catch {}
  New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
  try {
    Add-Type -AssemblyName System.Speech
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.Rate = 0
    $synth.SpeakToFile($SpokenText, $SpokenWav) | Out-Null
    $synth.Dispose()
    if (-not (Test-Path -LiteralPath $SpokenWav)) { throw 'SpeechSynthesizer produced no WAV (no offline voice installed?)' }
  } catch {
    fail 'assets' ('spoken track generation failed: ' + $_.Exception.Message)
  }
  try {
    Invoke-Ffmpeg @('-y', '-i', $SpokenWav, '-af', 'loudnorm=I=-14:TP=-1:LRA=11,apad=whole_dur=30', '-t', '30', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2', $SpokenM4a)
    Invoke-Ffmpeg @('-y', '-f', 'lavfi', '-i', 'anoisesrc=d=30:c=pink:a=0.10', '-af', 'lowpass=f=2200,loudnorm=I=-20:TP=-2:LRA=11', '-t', '30', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2', $MusicM4a)
    Invoke-Ffmpeg @('-y', '-f', 'lavfi', '-i', 'testsrc2=size=1080x1920:rate=30:duration=30', '-i', $SpokenM4a, '-map', '0:v', '-map', '1:a', '-t', '30', '-c:v', 'h264', '-preset', 'fast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', $ClipMp4)
    Invoke-Ffmpeg @('-y', '-f', 'lavfi', '-i', 'color=c=0x1e293b:s=512x512:d=1:rate=1,drawtext=text=CUTDESK:fontsize=120:fontcolor=white:x=(w-text_w)/2:y=(h-text_h)/2', '-frames:v', '1', $LogoPng)
  } catch {
    fail 'assets' ('ffmpeg asset generation failed: ' + $_.Exception.Message)
  }
  foreach ($a in @($SpokenM4a, $MusicM4a, $ClipMp4, $LogoPng)) {
    if (-not (Test-Path -LiteralPath $a)) { fail 'assets' ('missing generated asset: ' + $a) }
  }

  # ---- 3. MCP server --------------------------------------------------------
  step 'mcp-server-start'
  $py = Resolve-Python
  if (-not $py) { fail 'mcp-server-start' 'no Python interpreter found (repo .venv or python on PATH)' }
  try { Start-Server $py } catch { fail 'mcp-server-start' ('could not start MCP server: ' + $_.Exception.Message) }
  $up = $false
  try { $up = Invoke-Health '90' } catch {}
  if (-not $up) {
    $err = ''
    if (Test-Path -LiteralPath $script:serverStderr) { $err = (Get-Content -Raw -LiteralPath $script:serverStderr) }
    $detail = 'MCP server did not become healthy on port ' + $Port + ' in 90 s'
    if ($err) { $detail = $detail + ' | server log: ' + $err }
    fail 'mcp-server-start' $detail
  }

  # ---- 4. MCP tool sequence --------------------------------------------------
  $ProjectName = 'a1689-smoke'
  step 'create-project'
  try {
    Invoke-Mcp 'create_project' @{ name = $ProjectName; preset = 'shorts'; dry_run = $true } | Out-Null
    $create = Invoke-Mcp 'create_project' @{ name = $ProjectName; preset = 'shorts'; dry_run = $false }
    if (-not $create.result) { fail 'create-project' 'create_project returned no result' }
  } catch { fail 'create-project' $_.Exception.Message }

  step 'import-assets'
  try {
    Invoke-Mcp 'import_asset' @{ path = $ClipMp4; dry_run = $true } | Out-Null
    $importClip = Invoke-Mcp 'import_asset' @{ path = $ClipMp4; dry_run = $false }
    $AssetClip = $importClip.result.asset_id
    if (-not $AssetClip) { throw 'import_asset(clip) returned no asset_id' }
    Invoke-Mcp 'import_asset' @{ path = $SpokenM4a; dry_run = $true } | Out-Null
    $importSpoken = Invoke-Mcp 'import_asset' @{ path = $SpokenM4a; dry_run = $false }
    $AssetSpoken = $importSpoken.result.asset_id
    if (-not $AssetSpoken) { throw 'import_asset(spoken) returned no asset_id' }
  } catch { fail 'import-assets' $_.Exception.Message }

  step 'add-clip-trim'
  try {
    Invoke-Mcp 'add_clip' @{ project_id = $ProjectName; track = 'video'; asset_id = $AssetClip; in = 0; out = 30; at = 0; dry_run = $true } | Out-Null
    $add = Invoke-Mcp 'add_clip' @{ project_id = $ProjectName; track = 'video'; asset_id = $AssetClip; in = 0; out = 30; at = 0; dry_run = $false }
    $ClipId = $add.result.clip_id
    if (-not $ClipId) { throw 'add_clip returned no clip_id' }
    Invoke-Mcp 'add_clip' @{ project_id = $ProjectName; track = 'audio'; asset_id = $AssetSpoken; in = 0; out = 30; at = 0; dry_run = $true } | Out-Null
    Invoke-Mcp 'add_clip' @{ project_id = $ProjectName; track = 'audio'; asset_id = $AssetSpoken; in = 0; out = 30; at = 0; dry_run = $false } | Out-Null
    Invoke-Mcp 'trim' @{ project_id = $ProjectName; clip_id = $ClipId; in = 0; out = 28; dry_run = $true } | Out-Null
    Invoke-Mcp 'trim' @{ project_id = $ProjectName; clip_id = $ClipId; in = 0; out = 28; dry_run = $false } | Out-Null
  } catch { fail 'add-clip-trim' $_.Exception.Message }

  step 'overlay-logo'
  try {
    Invoke-Mcp 'overlay_logo' @{ project_id = $ProjectName; position = 'top-right'; opacity = 0.9; safe_zone = $true; dry_run = $true } | Out-Null
    Invoke-Mcp 'overlay_logo' @{ project_id = $ProjectName; position = 'top-right'; opacity = 0.9; safe_zone = $true; dry_run = $false } | Out-Null
  } catch { fail 'overlay-logo' $_.Exception.Message }

  step 'caption-burn'
  try {
    Invoke-Mcp 'transcribe_caption' @{ project_id = $ProjectName; dry_run = $true } | Out-Null
    Invoke-Mcp 'transcribe_caption' @{ project_id = $ProjectName; dry_run = $false } | Out-Null
  } catch { fail 'caption-burn' $_.Exception.Message }

  step 'duck-music'
  try {
    Invoke-Mcp 'duck_music' @{ project_id = $ProjectName; dry_run = $true } | Out-Null
    Invoke-Mcp 'duck_music' @{ project_id = $ProjectName; dry_run = $false } | Out-Null
  } catch { fail 'duck-music' $_.Exception.Message }

  step 'loudness'
  try {
    Invoke-Mcp 'loudness' @{ project_id = $ProjectName; dry_run = $true } | Out-Null
    Invoke-Mcp 'loudness' @{ project_id = $ProjectName; dry_run = $false } | Out-Null
  } catch { fail 'loudness' $_.Exception.Message }

  step 'render'
  try {
    Invoke-Mcp 'render' @{ project_id = $ProjectName; preset = 'shorts'; dry_run = $true } | Out-Null
    $render = Invoke-Mcp 'render' @{ project_id = $ProjectName; preset = 'shorts'; dry_run = $false }
    $JobId = $render.result.job_id
    if (-not $JobId) { throw 'render returned no job_id' }
  } catch { fail 'render' $_.Exception.Message }

  step 'poll-job'
  $JobPath = $null
  $deadline = (Get-Date).AddSeconds(1800)
  while (-not $JobPath) {
    if ((Get-Date) -gt $deadline) { fail 'poll-job' 'render job did not complete within 1800 s' }
    try {
      $job = Invoke-Mcp 'get_job' @{ job_id = $JobId; dry_run = $false }
      $status = $job.result.status
      if ($status -eq 'done') { $JobPath = $job.result.output }
      elseif ($status -eq 'failed' -or $status -eq 'cancelled') { fail 'poll-job' ('render job ended with status: ' + $status) }
    } catch { fail 'poll-job' $_.Exception.Message }
    Start-Sleep -Seconds 5
  }
  try { Copy-Output $JobPath $OutFile } catch { fail 'poll-job' ('could not copy render output to ' + $OutFile + ': ' + $_.Exception.Message) }

  # ---- 5. Loudness report and output verification ---------------------------
  step 'loudness-report'
  try {
    $L = Get-Loudness $OutFile
    $report = [ordered]@{ file = $OutFile; integrated_lufs = $L.input_i; true_peak_dbtp = $L.input_tp; target_integrated_lufs = -14.0; target_true_peak_dbtp = -1.0; measured_at = (Get-Date).ToUniversalTime().ToString('o') }
    $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $ReportFile -Encoding utf8
  } catch { fail 'loudness-report' ('could not write loudness report: ' + $_.Exception.Message) }

  step 'verify-output'
  try {
    if (-not (Test-Path -LiteralPath $OutFile)) { fail 'verify-output' 'output.mp4 is missing' }
    $ff = Join-Path $WorkDir 'ffprobe.json'
    $proc = Start-Process -FilePath 'ffprobe' -NoNewWindow -Wait -PassThru -ArgumentList @('-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', $OutFile) -RedirectStandardOutput $ff
    if (-not (Test-Path -LiteralPath $ff)) { fail 'verify-output' 'ffprobe produced no JSON' }
    $probe = Get-Content -Raw -LiteralPath $ff | ConvertFrom-Json
    if (-not $probe.format) { fail 'verify-output' 'ffprobe JSON has no format section' }
    $dur = [double]$probe.format.duration
    if ($dur -lt 29 -or $dur -gt 31) { fail 'verify-output' ('duration ' + $dur + ' s outside 29-31 s') }
    $video = @($probe.streams | Where-Object { $_.codec_type -eq 'video' })[0]
    if ($null -eq $video -or $video.codec_name -notmatch 'h264') { fail 'verify-output' ('video codec not h264: ' + $(if ($video) { $video.codec_name } else { 'none' })) }
    if ([int]$video.width -ne 1080 -or [int]$video.height -ne 1920) { fail 'verify-output' ('resolution not 1080x1920: ' + $video.width + 'x' + $video.height) }
    $audio = @($probe.streams | Where-Object { $_.codec_type -eq 'audio' })[0]
    if ($null -eq $audio -or $audio.codec_name -notmatch 'aac') { fail 'verify-output' ('audio codec not aac: ' + $(if ($audio) { $audio.codec_name } else { 'none' })) }
  } catch { fail 'verify-output' $_.Exception.Message }

  # ---- 6. All checks passed --------------------------------------------------
  step 'pass'
  Write-Host 'PASS'
  exit 0
}
catch {
  fail $script:stepName $_.Exception.Message
}
finally {
  Stop-Server
}
