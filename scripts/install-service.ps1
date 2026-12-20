# A1747: install-service.ps1 - install/start/stop/status/uninstall the CutDesk
# MCP server as a Windows Scheduled Task named 'CutDesk'. PowerShell 7.
#
# Config is read only through the repo module engine.config (server(),
# work_dir()); the bearer token is never printed, logged or embedded - only
# the boolean tokenConfigured leaves the config step. The script contains no
# machine names, no drive-letter Dev paths and no UNC shares.

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('install', 'uninstall', 'status', 'start', 'stop')]
    [string]$Action,

    [switch]$WhatIf,

    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),

    [string]$PythonPath = '',

    [string]$RunAsAccount = ''
)

$ErrorActionPreference = 'Stop'

if (-not $PythonPath) {
    $PythonPath = Join-Path $RepoRoot '.venv\Scripts\python.exe'
}
if (-not $RunAsAccount) {
    $RunAsAccount = "$env:USERDOMAIN\$env:USERNAME"
}
$accountLeaf = ($RunAsAccount -split '\\')[-1]
if ($accountLeaf -match '(?i)^(system|localsystem|networkservice|localservice)$') {
    [Console]::Error.WriteLine('Refused: LocalSystem cannot read network shares; run the CutDesk task as a domain or local user account instead.')
    exit 1
}

# a. The venv python must exist for the config step and the launch command.
if (-not (Test-Path -LiteralPath $PythonPath)) {
    [Console]::Error.WriteLine("venv python not found at $PythonPath; create it with python -m venv .venv and pip install -e .")
    exit 1
}

# b. Read the config through the repo module, never by parsing TOML here.
#    Only the boolean tokenConfigured is reported; the token value itself is
#    never passed to stdout, stderr or logs.
$pythonCode = "import json,sys; sys.path.insert(0, r'$RepoRoot'); import engine.config as c; s=c.server(); print(json.dumps({'port': s['port'], 'tokenConfigured': bool(s['token']), 'workDir': str(c.work_dir())}))"
$cfgLines = @(& $PythonPath -c $pythonCode)
$cfgLine = ($cfgLines | Where-Object { "$_".Trim() }) | Select-Object -Last 1
if (-not $cfgLine) {
    [Console]::Error.WriteLine("Could not read config through engine.config using $PythonPath; check the config.toml in $RepoRoot")
    exit 1
}
$cfg = $cfgLine | ConvertFrom-Json
$port = [int]$cfg.port
$tokenConfigured = [bool]$cfg.tokenConfigured
$workDir = [string]$cfg.workDir

# c. Forbidden ports; refused for every action, -WhatIf included.
$forbiddenPorts = @(8000, 8001, 8002)
if ($forbiddenPorts -contains $port) { [Console]::Error.WriteLine("Refused: port $port is in the forbidden range 8000-8002; change [server] port (default 8003) in config.toml."); exit 1 }

# d. Port-free check. In -WhatIf the state is only recorded; a real install
#    or start refuses a busy port.
$portFree = $true
$ownerPid = $null
if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) {
    $listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($listener) {
        $portFree = $false
        $ownerPid = [int]$listener.OwningProcess
    }
}
if (-not $portFree -and -not $WhatIf -and ($Action -eq 'install' -or $Action -eq 'start')) {
    [Console]::Error.WriteLine("Port $port is already in use by PID $ownerPid; stop that process or change [server] port in config.toml.")
    exit 1
}

# e. Token check: refuse when no MCP token is configured.
if (-not $tokenConfigured) {
    [Console]::Error.WriteLine('No MCP token configured: set the environment variable CUTDESK_MCP_TOKEN or add [auth] token to the gitignored config.local.toml.')
    exit 1
}

# f. Build the launch description.
$logDir = Join-Path $workDir 'logs'
$pidFile = Join-Path $workDir 'cutdesk.pid'
$taskName = 'CutDesk'
$mechanism = 'ScheduledTask'

# g. -WhatIf prints ONE JSON object to stdout and nothing else, then exits 0.
if ($WhatIf) {
    $plannedActions = @(
        "Create directory $logDir",
        "Register scheduled task $taskName (AtStartup, restart on failure, run as $RunAsAccount)",
        "Write PID file $pidFile on start"
    )
    $whatIfObject = [ordered]@{
        action          = $Action
        whatIf          = $true
        port            = $port
        portFree        = $portFree
        ownerPid        = $ownerPid
        tokenConfigured = $tokenConfigured
        venvPath        = $PythonPath
        launch          = [ordered]@{
            executable       = $PythonPath
            arguments        = @('cutdesk_mcp/server.py')
            workingDirectory = $RepoRoot
        }
        logDir          = $logDir
        pidFile         = $pidFile
        taskName        = $taskName
        mechanism       = $mechanism
        runAsAccount    = $RunAsAccount
        idempotent      = $true
        plannedActions  = $plannedActions
    }
    $whatIfObject | ConvertTo-Json -Depth 6
    exit 0
}

# h. Real actions.
switch ($Action) {
    'install' {
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
        $taskAction = New-ScheduledTaskAction -Execute $PythonPath -Argument 'cutdesk_mcp/server.py' -WorkingDirectory $RepoRoot
        $trigger = New-ScheduledTaskTrigger -AtStartup
        $settings = New-ScheduledTaskSettingsSet -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
        $principal = New-ScheduledTaskPrincipal -UserId $RunAsAccount -LogonType S4U
        Register-ScheduledTask -TaskName $taskName -Action $taskAction -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
        Write-Output "Scheduled task '$taskName' registered; work dir kept at $workDir"
    }
    'start' {
        Start-ScheduledTask -TaskName $taskName
        Start-Sleep -Seconds 2
        $server = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
            Where-Object { $_.CommandLine -match 'cutdesk_mcp/server\.py' } |
            Select-Object -First 1
        if ($server) {
            Set-Content -LiteralPath $pidFile -Value ([string]$server.ProcessId) -Encoding ascii -NoNewline
        }
        Write-Output "Scheduled task '$taskName' started"
    }
    'stop' {
        if (-not (Test-Path -LiteralPath $pidFile)) {
            [Console]::Error.WriteLine("PID file not found at $pidFile; the service is not recorded as running and nothing is stopped.")
            exit 1
        }
        $pidText = Get-Content -LiteralPath $pidFile -Raw
        $serverPid = 0
        if (-not $pidText -or -not [int]::TryParse($pidText.Trim(), [ref]$serverPid) -or $serverPid -le 0) {
            [Console]::Error.WriteLine("PID file $pidFile does not name a valid process id; refusing to stop by name.")
            exit 1
        }
        $running = Get-Process -Id $serverPid -ErrorAction SilentlyContinue
        if (-not $running) {
            [Console]::Error.WriteLine("PID $serverPid from $pidFile is not running; nothing to stop.")
            exit 1
        }
        Stop-Process -Id $serverPid
        Remove-Item -LiteralPath $pidFile -Force
        Write-Output "Stopped server PID $serverPid"
    }
    'status' {
        $task = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
        $pidAlive = $false
        if (Test-Path -LiteralPath $pidFile) {
            $pidText = Get-Content -LiteralPath $pidFile -Raw
            $statusPid = 0
            if ([int]::TryParse($pidText.Trim(), [ref]$statusPid)) {
                $pidAlive = [bool](Get-Process -Id $statusPid -ErrorAction SilentlyContinue)
            }
        }
        $statusObject = [ordered]@{
            taskName   = $taskName
            mechanism  = $mechanism
            registered = [bool]$task
            taskState  = if ($task) { [string]$task.State } else { 'Missing' }
            port       = $port
            portFree   = $portFree
            ownerPid   = $ownerPid
            pidFile    = $pidFile
            pidAlive   = $pidAlive
            workDir    = $workDir
            logDir     = $logDir
        }
        $statusObject | ConvertTo-Json -Depth 4
    }
    'uninstall' {
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
        Write-Output "Scheduled task '$taskName' unregistered; work dir kept at $workDir"
    }
}
