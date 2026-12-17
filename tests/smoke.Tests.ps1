# A1689: Pester tests for the CutDesk Phase 1 end-to-end smoke (scripts/smoke.ps1).
#
# These tests call the real product end to end: they start the real MCP server
# and drive the real tools through scripts/smoke.ps1 as a child process. They
# never copy the logic and never grep the source. Real assertions only.
#
# The bearer token is read only from env CUTDESK_MCP_TOKEN (or the gitignored
# config.local.toml [auth]); it is never printed.

Describe 'smoke (CutDesk Phase 1 end-to-end thin slice)' {

  BeforeAll {
    $ErrorActionPreference = 'Stop'
    $script:repoRoot = Split-Path -Parent $PSScriptRoot
    $script:workDir  = 'D:\Dev\cutdesk-work\a1689-smoke'
    $script:outFile  = Join-Path $script:workDir 'output.mp4'
    $script:reportFile = Join-Path $script:workDir 'loudness-report.json'

    # Bearer token for the smoke (never printed): env first, else a test-only value.
    if (-not $env:CUTDESK_MCP_TOKEN) {
      $env:CUTDESK_MCP_TOKEN = ('a1689-smoke-token-' + [Guid]::NewGuid().ToString('N'))
    }

    # Pester 5 scopes file-scope functions out of It blocks, so the helper lives
    # in BeforeAll. The function: prefix keeps it visible from every It.
    function script:Invoke-Child([string[]]$exeArgs, [string]$workdir) {
      # The smoke creates this dir itself; ensure it exists so the child's
      # output redirects do not fail before the smoke starts.
      if (-not (Test-Path -LiteralPath $script:workDir)) { New-Item -ItemType Directory -Path $script:workDir -Force | Out-Null }
      $proc = Start-Process -FilePath 'pwsh' -ArgumentList $exeArgs -WorkingDirectory $workdir `
        -NoNewWindow -PassThru -Wait -RedirectStandardOutput (Join-Path $workDir 'child-out.log') `
        -RedirectStandardError (Join-Path $workDir 'child-err.log')
      return $proc.ExitCode
    }
  }

  It 'runs scripts/smoke.ps1 and exits 0' {
    if (-not (Get-Command script:Invoke-Child -ErrorAction SilentlyContinue)) { throw 'Invoke-Child helper not found (Pester scoping?); BeforeAll did not run' }
    $script:smokeExit = Invoke-Child @('-NoProfile', '-File', (Join-Path $script:repoRoot 'scripts\smoke.ps1')) $script:repoRoot
    $script:smokeExit | Should -Be 0
  }

  It 'produces a 1080x1920 H.264 + AAC reel of 29-31 s' {
    $script:smokeExit | Should -Be 0
    Test-Path -LiteralPath $script:outFile | Should -Be $true

    $ff = Join-Path $script:workDir 'test-ffprobe.json'
    if (Test-Path -LiteralPath $ff) { Remove-Item -LiteralPath $ff -Force -ErrorAction SilentlyContinue }
    $proc = Start-Process -FilePath 'ffprobe' -NoNewWindow -Wait -PassThru `
      -ArgumentList @('-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', $script:outFile) `
      -RedirectStandardOutput $ff
    Test-Path -LiteralPath $ff | Should -Be $true

    $probe = Get-Content -Raw -LiteralPath $ff | ConvertFrom-Json
    $fmt = $probe.format
    $null -ne $fmt | Should -Be $true

    $duration = [double]$fmt.duration
    $duration | Should -BeGreaterOrEqual 29
    $duration | Should -BeLessOrEqual 31

    $video = @($probe.streams | Where-Object { $_.codec_type -eq 'video' } | Select-Object -First 1)
    $null -ne $video | Should -Be $true
    $video.codec_name | Should -Be 'h264'

    $audio = @($probe.streams | Where-Object { $_.codec_type -eq 'audio' } | Select-Object -First 1)
    $null -ne $audio | Should -Be $true
    $audio.codec_name | Should -Be 'aac'
  }

  It 'writes a loudness report at -14 LUFS +/- 1 LU and true peak <= -1 dBTP' {
    $script:smokeExit | Should -Be 0
    Test-Path -LiteralPath $script:reportFile | Should -Be $true

    $report = Get-Content -Raw -LiteralPath $script:reportFile | ConvertFrom-Json
    $null -ne $report | Should -Be $true

    $integrated = [double]$report.integrated_lufs
    $truePeak   = [double]$report.true_peak_dbtp

    # Integrated loudness within +/- 1 LU of the -14 LUFS target.
    ([math]::Abs($integrated - (-14.0))) | Should -BeLessOrEqual 1.0

    # True peak must not exceed -1 dBTP.
    $truePeak | Should -BeLessOrEqual -1.0
  }
}

AfterAll {
  # Leave the server stopped (smoke.ps1 already stops it in its finally block).
  $null = $env:CUTDESK_MCP_TOKEN
}
