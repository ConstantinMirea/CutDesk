# A1689: Pester tests for scripts/smoke.ps1.
#
# Runs the real product end to end (smoke.ps1 as a child process from the repo
# root) and asserts on the exit code plus the artifacts it produces under
# D:\Dev\cutdesk-work\a1689-smoke\. Real assertions only - no source greps, no
# helper functions, no new files.
#
# Pester 5 scoping note: file-scope functions are NOT visible inside
# BeforeAll/It blocks, so this test defines none. The smoke runs once in a
# single BeforeAll and every It block asserts only on the $script: variables
# captured there and on the output files.
BeforeAll {
    # Resolve the repo root (this file lives in <repo>/tests).
    $script:repoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
    Push-Location $script:repoRoot
    try {
        $smokePath = Join-Path $script:repoRoot 'scripts' 'smoke.ps1'
        $script:smokeStdout = @()
        $script:smokeStderr = @()
        & pwsh -NoProfile -File $smokePath 2>&1 | ForEach-Object {
            if ($_.Exception -ne $null) {
                $script:smokeStderr += $_.ToString()
            }
            else {
                $script:smokeStdout += $_.ToString()
            }
        }
        $script:smokeExit = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    $script:smokeDir = 'D:\Dev\cutdesk-work\a1689-smoke'
    $script:outputMp4 = Join-Path $script:smokeDir 'output.mp4'
    $script:ffprobeReport = Join-Path $script:smokeDir 'ffprobe-report.json'
    $script:loudnessReport = Join-Path $script:smokeDir 'loudness-report.json'
}

Describe 'smoke' {
    It 'exits 0' {
        $script:smokeExit | Should -Be 0
        if ($script:smokeExit -ne 0) {
            Write-Verbose ("smoke stdout: " + ($script:smokeStdout -join "`n"))
            Write-Verbose ("smoke stderr: " + ($script:smokeStderr -join "`n"))
        }
    }

    It 'produces output.mp4 (> 0 bytes)' {
        $script:outputMp4 | Should -Exist
        (Get-Item -LiteralPath $script:outputMp4).Length | Should -BeGreaterThan 0
    }

    It 'reports 1080x1920, h264, aac, duration 29-31 s' {
        $script:ffprobeReport | Should -Exist
        $probe = Get-Content -LiteralPath $script:ffprobeReport -Raw | ConvertFrom-Json
        [int]$probe.width | Should -Be 1080
        [int]$probe.height | Should -Be 1920
        $probe.video_codec | Should -Be 'h264'
        $probe.audio_codec | Should -Be 'aac'
        $dur = [double]$probe.duration_seconds
        $dur | Should -BeGreaterOrEqual 29
        $dur | Should -BeLessOrEqual 31
    }

    It 'reports integrated loudness -14 LUFS +/- 1 LU and true peak <= -1 dBTP' {
        $script:loudnessReport | Should -Exist
        $loud = Get-Content -LiteralPath $script:loudnessReport -Raw | ConvertFrom-Json
        $integrated = [double]$loud.integrated_lufs
        $integrated | Should -BeLessOrEqual -13
        $integrated | Should -BeGreaterOrEqual -15
        $loud.PSObject.Properties['true_peak_dbtp'] | Should -Not -BeNullOrEmpty
        $truePeak = [double]$loud.true_peak_dbtp
        $truePeak | Should -BeLessOrEqual -1.0
    }

    It 'exits 1 and prints the failing step name when no bearer token is set and the server is stopped' {
        # This path only holds when no token is configured: env CUTDESK_MCP_TOKEN
        # unset and no gitignored config.local.toml [auth] token. With the MCP
        # server stopped (nothing listening on 127.0.0.1:8003) the smoke must
        # fail the 'config-auth' step, print it, and exit 1.
        $env:CUTDESK_MCP_TOKEN = $null
        $localConfig = Join-Path $script:repoRoot 'config.local.toml'
        if (Test-Path -LiteralPath $localConfig) {
            Set-ItResult -Skipped -Because 'config.local.toml supplies a bearer token, so the no-token failure path does not apply on this machine'
            return
        }
        $serverUp = $false
        try {
            $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8003/health' -TimeoutSec 3 -ErrorAction SilentlyContinue
            if ($health.status -eq 'ok') {
                $serverUp = $true
            }
        } catch {
            # not listening - the expected state for this test
        }
        if ($serverUp) {
            Set-ItResult -Skipped -Because 'the MCP server is already running on port 8003, so the stopped-server failure path does not apply'
            return
        }
        $childOutput = @()
        $childExit = 1
        Push-Location $script:repoRoot
        try {
            $childOutput = @(pwsh -NoProfile -File (Join-Path $script:repoRoot 'scripts' 'smoke.ps1') 2>&1)
            $childExit = $LASTEXITCODE
        } finally {
            Pop-Location
        }
        $childText = ($childOutput | ForEach-Object { $_.ToString() }) -join "`n"
        $childExit | Should -Be 1
        $childText | Should -Match 'config-auth'
    }
}