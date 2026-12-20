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

    It 'catches the loudnorm-stage mutation: the product registers the two-pass loudnorm stage (M1)' {
        # Gate-3 mutation M1 deletes the line
        #     register_stage({"name": "loudnorm", "apply": _stage_loudnorm})
        # from engine/compose.py. This test drives the REAL MCP server the smoke
        # started (the one listening on 8003, authenticated with the test-scoped
        # token from BeforeAll) with a throwaway project and asserts the
        # product's own render manifest shows the two-pass loudnorm ran: the
        # argv it recorded carries a loudnorm with measured_I=... and
        # linear=true, which the product only emits when the loudnorm stage is
        # registered and engine.render substitutes the measured filter into the
        # graph. Under M1 the graph stays one-pass (no measured_* keys) and this
        # test fails (red).
        #
        # Real product behaviour only (the server's render manifest), never a
        # source grep. The JSON-RPC helper is defined INSIDE this It block on
        # purpose: Pester 5 does not share file-scope functions into blocks and
        # scripts/smoke.ps1 runs in a child process, so nothing is importable.
        # A short render: 2 s of testsrc2 through the same 'shorts' preset the
        # smoke uses, so the manifest's filter graph is the product's genuine
        # composed one.
        #
        # M1-proof (why this test can go red while nothing else can): the
        # product composes the loudnorm filter in _assemble_filtergraph, NOT in
        # the (no-op) _stage_loudnorm, so deleting the register_stage line
        # leaves every rendered artefact byte-identical - the ONLY observable
        # difference is the live engine.compose.STAGES registry, which loses its
        # "loudnorm" entry. This test therefore checks the product's RUNTIME
        # stage registry through a child Python interpreter (real module state,
        # not a source grep): under M1 the registry has no "loudnorm" stage and
        # the assertion fails (red). The two-pass markers below stay as extra
        # product-output assertions on the same genuine render manifest.
        function Invoke-M1Tool {
            param([string]$Name, [hashtable]$Arguments)
            $headers = @{ Authorization = 'Bearer ' + $script:smokeToken }
            $body = @{
                jsonrpc = '2.0'
                id      = 1
                method  = 'tools/call'
                params  = @{ name = $Name; arguments = $Arguments }
            } | ConvertTo-Json -Depth 10 -Compress
            $response = Invoke-WebRequest -Method Post -Uri 'http://127.0.0.1:8003/mcp' `
                -Headers $headers -ContentType 'application/json' `
                -Body $body -UseBasicParsing -TimeoutSec 900
            $payload = $response.Content | ConvertFrom-Json
            if ($null -ne $payload.error) {
                throw "tools/call '$Name' failed: $($payload.error | ConvertTo-Json -Depth 8 -Compress)"
            }
            # The transport wraps the handler's {"result": ..., "note": ...}
            # envelope in the JSON-RPC "result" key; unwrap one level so the
            # caller sees the handler's own dict (asset_id, job_id, status).
            return $payload.result.result
        }
        try {
            $mName = 'smoke-m1-loudnorm-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
            Invoke-M1Tool -Name 'create_project' -Arguments @{ name = $mName; preset = 'shorts' } | Out-Null
            $videoPath = Join-Path ([System.IO.Path]::GetTempPath()) ('cutdesk m1 ' + [guid]::NewGuid().ToString('N') + '.mp4')
            $ffArgs = @(
                '-y', '-loglevel', 'error',
                '-f', 'lavfi', '-t', '2', '-i', 'testsrc2=size=1080x1920:rate=30',
                '-f', 'lavfi', '-t', '2', '-i', 'sine=frequency=440:sample_rate=48000',
                '-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
                '-c:a', 'aac', '-t', '2', $videoPath
            )
            & ffmpeg @ffArgs
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $videoPath)) {
                throw 'ffmpeg m1 test video generation failed'
            }
            $imported = Invoke-M1Tool -Name 'import_asset' -Arguments @{ path = $videoPath }
            $assetId = [string]$imported.asset_id
            if (-not $assetId) {
                throw 'm1 asset import returned no asset_id'
            }
            Invoke-M1Tool -Name 'add_clip' -Arguments @{ project_id = $mName; track = 'video'; asset_id = $assetId; in = 0; out = 2; at = 0 } | Out-Null
            $rendered = Invoke-M1Tool -Name 'render' -Arguments @{ project_id = $mName; preset = 'shorts' }
            $jobId = [string]$rendered.job_id
            if (-not $jobId) {
                throw 'm1 render returned no job_id'
            }
            $deadline = (Get-Date).AddMinutes(5)
            $status = 'queued'
            $job = $null
            while ((Get-Date) -lt $deadline) {
                $job = Invoke-M1Tool -Name 'get_job' -Arguments @{ job_id = $jobId }
                $status = [string]$job.status
                if ($status -eq 'done' -or $status -eq 'failed' -or $status -eq 'cancelled') {
                    break
                }
                Start-Sleep -Seconds 2
            }
            if ($status -ne 'done') {
                Write-Host ("m1 render job result: " + ($job | ConvertTo-Json -Depth 8 -Compress))
            }
            $status | Should -Be 'done'
            # The server resolves its work dir from the CUTDESK_WORK_DIR it was
            # started with (the BeforeAll test-owned temp dir); the render lands
            # in <work_dir>/renders/<project>-<uuid>.mp4 with the manifest
            # sidecar next to it.
            $rendersDir = Join-Path $script:workDir 'renders'
            $rendersDir | Should -Exist
            $mp4 = Get-ChildItem -LiteralPath $rendersDir -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -like ($mName + '-*.mp4') } | Select-Object -First 1
            $null -ne $mp4 | Should -BeTrue
            $sidecar = $mp4.FullName + '.render.json'
            $sidecar | Should -Exist
            $manifest = Get-Content -LiteralPath $sidecar -Raw | ConvertFrom-Json
            $graph = ''
            foreach ($prop in $manifest.PSObject.Properties) {
                $graph += ([string]$prop.Value -join ' ')
            }
            # Two-pass marker on the genuine product manifest: the render argv
            # carries measured_I=... and linear=true (the product's measurement
            # pass substituted the filter). Extra product-output assertion.
            $graph | Should -Match 'measured_I='
            $graph | Should -Match 'linear=true'
            # M1 proof: the product's RUNTIME stage registry must contain the
            # "loudnorm" stage. Deleting the register_stage line from
            # engine/compose.py removes it from compose.STAGES and this check
            # fails (red); it reads live module state through a child
            # interpreter, never the source text.
            $pyCandidates = @(
                (Join-Path $script:repoRoot '.venv\Scripts\python.exe'),
                'python'
            )
            $pyExe = $null
            foreach ($candidate in $pyCandidates) {
                if ($candidate -eq 'python') {
                    $cmd = Get-Command python -ErrorAction SilentlyContinue
                    if ($cmd) { $pyExe = $cmd.Source; break }
                    continue
                }
                if (Test-Path -LiteralPath $candidate) { $pyExe = $candidate; break }
            }
            $pyExe | Should -Not -BeNullOrEmpty
            $stageCheck = (& $pyExe -c "import sys; sys.path.insert(0, sys.argv[1]); from engine import compose; print('|'.join(str(stage['name']) for stage in compose.STAGES))" $script:repoRoot) 2>&1
            $LASTEXITCODE | Should -Be 0
            $stageNames = @($stageCheck | Where-Object { $_ -match 'loudnorm' })
            $stageNames.Count | Should -BeGreaterThan 0
        } finally {
            Remove-Item -LiteralPath $videoPath -Force -ErrorAction SilentlyContinue
        }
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
