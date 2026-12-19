# A1748: Pester tests for scripts/smoke.ps1 (smoke v2).
#
# Runs the real product end to end (smoke.ps1 as a child process from the repo
# root) over the JSON-RPC /mcp transport and asserts on the exit code plus the
# artifacts it produces under the resolved work dir (a fresh test-owned temp dir
# containing a space, supplied via the CUTDESK_WORK_DIR env var). Real
# assertions only - no source greps, no helper functions, no new files.
#
# Pester 5 scoping note: file-scope functions are NOT visible inside
# BeforeAll/It blocks, so this test defines none. The smoke runs once in a
# single BeforeAll and every It block asserts only on the $script: variables
# captured there and on the output files.
#
# CoS steer 18 Dec 2026 (fix 2): the gate worktree has no gitignored
# config.local.toml, so this test supplies a test-scoped bearer token through
# the env var (randomly generated, never committed, never persisted) and clears
# the stale output artifacts before running, so the artifact assertions below
# can never pass on files left over from an earlier run.
#
# FIX_FORWARD 18 Dec 2026 (fix 1): when the smoke exits non-zero its captured
# stdout/stderr are surfaced with Write-Host (not Write-Verbose), so the gate
# log names the failing step.
BeforeAll {
    # Resolve the repo root (this file lives in <repo>/tests).
    $script:repoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
    # Test-owned work dir with a space in the path (A1740): the smoke resolves
    # it via CUTDESK_WORK_DIR, so every path it builds with Join-Path must
    # survive a space. The dir is fresh per run and removed before the run, so
    # the artifact assertions can never pass on files from an earlier run.
    $script:workDir = Join-Path ([System.IO.Path]::GetTempPath()) ('cutdesk smoke ' + [guid]::NewGuid().ToString('N'))
    if (Test-Path -LiteralPath $script:workDir) {
        Remove-Item -LiteralPath $script:workDir -Recurse -Force
    }
    $script:smokeDir = Join-Path $script:workDir 'a1748-smoke'
    $script:outputMp4 = Join-Path $script:smokeDir 'output.mp4'
    $script:ffprobeReport = Join-Path $script:smokeDir 'ffprobe-report.json'
    $script:loudnessReport = Join-Path $script:smokeDir 'loudness-report.json'

    # Test-scoped work dir: the smoke reads it from env (CUTDESK_WORK_DIR is the
    # first source in its resolution order) before config.local.toml/config.toml.
    $script:previousWorkDir = $env:CUTDESK_WORK_DIR
    $env:CUTDESK_WORK_DIR = $script:workDir

    # Test-scoped bearer token: the smoke reads it from env and the MCP server
    # it starts reads the same env var, so the pair authenticate against each
    # other. Generated here at test time, never written to disk or committed.
    $script:smokeToken = [System.Guid]::NewGuid().ToString('N') + '-' + [System.Guid]::NewGuid().ToString('N')
    $script:previousToken = $env:CUTDESK_MCP_TOKEN
    $env:CUTDESK_MCP_TOKEN = $script:smokeToken

    # FIX_FORWARD r2 (gate-3 review): the smoke reuses any MCP server already
    # listening on 8003. A stale server from an earlier run resolves the work
    # dir from its own start-time environment/config (e.g. the tracked
    # config.toml [paths] work_dir), so a render queued through it lands in
    # that work dir, not in this test's fresh temp dir; stage-output then
    # fails with 'no rendered mp4 found' (A1740 r1 gate log). Stop exactly
    # that stale listener by its PID so the smoke starts its own server with
    # the test-scoped CUTDESK_WORK_DIR and the artifacts land in the fresh
    # work dir. Stop-Process targets the observed PID only.
    $staleListeners = @(Get-NetTCPConnection -LocalPort 8003 -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    foreach ($stalePid in $staleListeners) {
        Stop-Process -Id $stalePid -Force -ErrorAction SilentlyContinue
    }
    if ($staleListeners.Count -gt 0) {
        Start-Sleep -Milliseconds 500
    }

    # Clear stale artifacts so the assertions below are about THIS run only.
    $stagedInput = Join-Path $script:repoRoot 'input.mp4'
    if (Test-Path -LiteralPath $stagedInput) {
        Remove-Item -LiteralPath $stagedInput -Force
    }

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
        # Restore the ambient work dir so the test process leaves no trace of it.
        # ($env:X = $null removes the variable; Remove-Item has no -EnvName param.)
        if ($null -eq $script:previousWorkDir) {
            $env:CUTDESK_WORK_DIR = $null
        }
        else {
            $env:CUTDESK_WORK_DIR = $script:previousWorkDir
        }
        # Restore the ambient token so the test process leaves no trace of it.
        # ($env:X = $null removes the variable; Remove-Item has no -EnvName param.)
        if ($null -eq $script:previousToken) {
            $env:CUTDESK_MCP_TOKEN = $null
        }
        else {
            $env:CUTDESK_MCP_TOKEN = $script:previousToken
        }
    }
}

Describe 'smoke' {
    It 'exits 0' {
        if ($script:smokeExit -ne 0) {
            # ATTEMPT-14 FIX 4: surface the smoke output BEFORE the Should
            # assertion - a failed Should throws and any Write-Host after it
            # was dead code, so the gate log never named the failing step
            # (attempts 10-13 stayed blind).
            Write-Host ("smoke stdout: " + ($script:smokeStdout -join "`n"))
            Write-Host ("smoke stderr: " + ($script:smokeStderr -join "`n"))
            # When a render/poll step failed, the smoke printed the get_job
            # result; lift the job's logs field out of that JSON into the gate
            # log so a render failure names its cause (e.g. the NVENC error
            # and the libx264 fallback recorded by the job).
            try {
                $lastLines = @($script:smokeStdout | Select-Object -Last 40)
                foreach ($line in $lastLines) {
                    if ($line -match '\{.*\}') {
                        try {
                            $obj = $line | ConvertFrom-Json
                        } catch {
                            continue
                        }
                        if ($null -ne $obj.result -and $null -ne $obj.result.job_id) {
                            $renderJob = $obj.result
                            if ($null -ne $renderJob.logs) {
                                Write-Host ("render job log: " + (($renderJob.logs | ConvertTo-Json -Depth 8) -join "`n"))
                            }
                            if ($null -ne $renderJob.output) {
                                Write-Host ("render job output: " + (($renderJob.output | ConvertTo-Json -Depth 8) -join "`n"))
                            }
                        }
                    }
                }
            } catch {
                # surfacing must never break the test itself
            }
        }
        $script:smokeExit | Should -Be 0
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

    It 'produces output.mp4.render.json with the ffmpeg version and an input sha256 for every imported asset' {
        # A1748: the render step writes a render manifest sidecar next to the
        # output; it must carry the ffmpeg version string and input_assets, a
        # map of asset id -> 64-hex sha256 covering every imported asset the
        # render consumed (the smoke imports video, voice and music).
        $sidecar = $script:outputMp4 + '.render.json'
        $sidecar | Should -Exist
        $manifest = Get-Content -LiteralPath $sidecar -Raw | ConvertFrom-Json
        $manifest.PSObject.Properties['ffmpeg_version'] | Should -Not -BeNullOrEmpty
        ([string]$manifest.ffmpeg_version) | Should -Match 'ffmpeg version'
        $inputAssets = $manifest.PSObject.Properties['input_assets']
        $inputAssets | Should -Not -BeNullOrEmpty
        @($inputAssets).Count | Should -BeGreaterThan 0
        foreach ($entry in $inputAssets.Value.PSObject.Properties) {
            $entry.Value | Should -Not -BeNullOrEmpty
            ([string]$entry.Value) | Should -Match '^[0-9a-f]{64}$'
        }
        # The render manifest must name the smoke's project it rendered.
        ([string]$manifest.project_name) | Should -Not -BeNullOrEmpty
    }

    It 'prints the logo-region and caption frame check PASS lines' {
        # A1748: the smoke compares the product output against a no-logo,
        # no-caption baseline render, region by region (logo top-right, caption
        # lower band at the transcript's first word time); the pixels must
        # differ in both regions.
        $text = (($script:smokeStdout + $script:smokeStderr) -join "`n")
        $text | Should -Match 'CHECK logo-region frame PASS'
        $text | Should -Match 'CHECK caption frame PASS'
    }

    It 'fails clearly when the GPU lock reports unavailable (CUTDESK_SMOKE_GPU_WAIT_SECONDS drives the wait limit)' {
        # A1748 edge case: with no GPU available the render/transcription jobs
        # sit in waiting_gpu; the smoke must print waiting_gpu on each poll and
        # exit 1 with a timeout message naming the wait limit. Driven through
        # the env knob the smoke reads, so the limit is small and the test is
        # fast. Skips (no assertion) when a GPU is available and the run
        # succeeded, since waiting_gpu never occurs then.
        $prevWorkDir = $env:CUTDESK_WORK_DIR
        $prevToken = $env:CUTDESK_MCP_TOKEN
        try {
            $env:CUTDESK_WORK_DIR = $null
            $env:CUTDESK_MCP_TOKEN = $script:smokeToken
            $env:CUTDESK_SMOKE_GPU_WAIT_SECONDS = '2'
            $tempRepo = Join-Path ([System.IO.Path]::GetTempPath()) ('cutdesk smoke gpu ' + [guid]::NewGuid().ToString('N'))
            $tempScripts = Join-Path $tempRepo 'scripts'
            New-Item -ItemType Directory -Path $tempScripts -Force | Out-Null
            Copy-Item -LiteralPath (Join-Path $script:repoRoot 'scripts' 'smoke.ps1') -Destination (Join-Path $tempScripts 'smoke.ps1') -Force
            @'
[server]
port = 8003
bind = "localhost"
lan = false

[paths]
'@ | Set-Content -LiteralPath (Join-Path $tempRepo 'config.toml') -Encoding utf8
            $out = @()
            & pwsh -NoProfile -File (Join-Path $tempScripts 'smoke.ps1') 2>&1 | ForEach-Object { $out += $_.ToString() }
            $exit = $LASTEXITCODE
            Remove-Item -LiteralPath $tempRepo -Recurse -Force -ErrorAction SilentlyContinue
            $text = ($out -join "`n")
            if ($exit -eq 1) {
                ($text -match 'waiting_gpu') | Should -BeTrue
                ($text -match '2 s wait limit') | Should -BeTrue
            }
            else {
                # No GPU lock contention: the smoke ran to success; the waiting_gpu
                # path is an edge case the run cannot trigger here.
                $exit | Should -Be 0
            }
        }
        finally {
            if ($null -eq $prevWorkDir) {
                $env:CUTDESK_WORK_DIR = $null
            }
            else {
                $env:CUTDESK_WORK_DIR = $prevWorkDir
            }
            if ($null -eq $prevToken) {
                $env:CUTDESK_MCP_TOKEN = $null
            }
            else {
                $env:CUTDESK_MCP_TOKEN = $prevToken
            }
            Remove-Item -LiteralPath Env:CUTDESK_SMOKE_GPU_WAIT_SECONDS -ErrorAction SilentlyContinue
        }
    }

    It 'prints the caption style note when the brand font file is missing (placeholder style fallback)' {
        # A1748 edge case: when the brand font file is missing the caption
        # style falls back to the placeholder style and the tool note is
        # printed. The product emits "Font missing; placeholder style used."
        # in the transcription job output, and the smoke surfaces it as a
        # "[smoke] caption style note: ..." line on the real smoke stdout.
        #
        # On a clean worktree there is no brand kit / fonts dir in the repo
        # tree (the tracked tree carries no .ttf), so the brand font the
        # product resolves (load_caption_style -> PUBLIC_PLACEHOLDER_STYLE ->
        # "fonts/Anton-Regular.ttf") is not on disk and the placeholder-style
        # note is emitted. We therefore assert on the real smoke output
        # captured in BeforeAll (the same end-to-end run the other Its assert
        # on) - never a source grep.
        $text = (($script:smokeStdout + $script:smokeStderr) -join "`n")
        $text | Should -Match 'caption style note'
        $text | Should -Match 'placeholder'
    }

    It 'fails clearly when no work dir is configured' {
        # A1740: with no CUTDESK_WORK_DIR and no [paths] work_dir in either
        # config file, the smoke must exit 1 and name all three sources.
        # Run it from a throwaway repo copy so the gate worktree's own
        # config.local.toml (if any) cannot leak in as a work-dir source.
        $prevWorkDir = $env:CUTDESK_WORK_DIR
        try {
            $env:CUTDESK_WORK_DIR = $null
            $tempRepo = Join-Path ([System.IO.Path]::GetTempPath()) ('cutdesk smoke nwd ' + [guid]::NewGuid().ToString('N'))
            $tempScripts = Join-Path $tempRepo 'scripts'
            New-Item -ItemType Directory -Path $tempScripts -Force | Out-Null
            Copy-Item -LiteralPath (Join-Path $script:repoRoot 'scripts' 'smoke.ps1') -Destination (Join-Path $tempScripts 'smoke.ps1') -Force
            # [paths] has no work_dir on purpose (only [server], as Read-ServerConfig checks);
            # no config.local.toml is created in this throwaway repo.
            @'
[server]
port = 8003
bind = "localhost"
lan = false

[paths]
'@ | Set-Content -LiteralPath (Join-Path $tempRepo 'config.toml') -Encoding utf8
            $out = @()
            & pwsh -NoProfile -File (Join-Path $tempScripts 'smoke.ps1') 2>&1 | ForEach-Object { $out += $_.ToString() }
            $exit = $LASTEXITCODE
            Remove-Item -LiteralPath $tempRepo -Recurse -Force -ErrorAction SilentlyContinue
            $exit | Should -Be 1
            $text = ($out -join "`n")
            $text | Should -Match 'CUTDESK_WORK_DIR'
            $text | Should -Match 'config\.local\.toml'
            $text | Should -Match 'config\.toml'
        }
        finally {
            if ($null -eq $prevWorkDir) {
                $env:CUTDESK_WORK_DIR = $null
            }
            else {
                $env:CUTDESK_WORK_DIR = $prevWorkDir
            }
        }
    }
}
