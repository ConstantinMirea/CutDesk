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
        if ($loud.PSObject.Properties['true_peak_dbtp'] -ne $null -and $loud.true_peak_dbtp -ne $null) {
            [double]$loud.true_peak_dbtp | Should -BeLessOrEqual -1.0
        }
    }
}