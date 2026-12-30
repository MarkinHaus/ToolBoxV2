#!/usr/bin/env pwsh

# ============================================================
# ToolBoxV2 Installer v1.0.1 — Windows (PowerShell 5+)
# https://github.com/MarkinHaus/ToolBoxV2
#
# Usage:
#   irm https://raw.githubusercontent.com/MarkinHaus/ToolBoxV2/refs/heads/master/installer.ps1 | iex
#   .\installer.ps1 [-Mode native|uv|docker|source] [-Path <dir>] [-Config <file>]
#   .\installer.ps1 -Uninstall
#   .\installer.ps1 -Update
# ============================================================

[CmdletBinding()]
param(
    [string]$Mode       = "",
    [string]$Path       = "",
    [string]$Config     = "",
    [string]$AssumeYes  = "",   # "yes" | "no" | "" (ask)
    [string]$Branch     = "master",
    [string]$Source     = "",          # github | registry
    [string]$Version    = "",          # nightly | latest | x.x.x
    [string]$TbProfile  = "",          # local | server | developer -> tb -init <profile>
    [string]$Ui         = "",          # after install: cli | browser | none
    [string]$Autostart  = "",          # yes | no | "" (ask, preselected): tb tray autostart on
    [switch]$JsonOutput,
    [switch]$DryRun,
    [switch]$Uninstall,
    [switch]$Update,
    [switch]$Help
)
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest


# -----------------------------------------------------------------------------
# DISPLAY HEADER
# -----------------------------------------------------------------------------
Write-Host "**************************************************************************" -ForegroundColor DarkCyan
Write-Host "***████████╗*██████╗***██████╗**██╗*********██████╗***██████╗*██╗***██╗***" -ForegroundColor DarkCyan
Write-Host "***╚══██╔══╝██╔═══██╗*██╔═══██╗*██║*********██╔══██╗*██╔═══██╗*╚██╗██╔╝***" -ForegroundColor DarkCyan
Write-Host "******██║***██║***██║*██║***██║*██║*********██████╔╝*██║***██║**╚███╔╝****" -ForegroundColor DarkCyan
Write-Host "******██║***██║***██║*██║***██║*██║*********██╔══██╗*██║***██║**██╔██╗****" -ForegroundColor DarkCyan
Write-Host "******██║***╚██████╔╝*╚██████╔╝*███████╗****██████╔╝*╚██████╔╝*██╔╝*██╗***" -ForegroundColor DarkCyan
Write-Host "******╚═╝****╚═════╝***╚═════╝**╚══════╝****╚═════╝***╚═════╝**╚═╝**╚═╝***" -ForegroundColor DarkCyan
Write-Host "**************************************************************************" -ForegroundColor DarkCyan
Write-Host "Zero the Hero - ToolBoxV2 Core Installer" -ForegroundColor Cyan

# ── Constants ────────────────────────────────────────────────
$INSTALLER_VERSION    = "1.0.1"
$TB_ARTIFACT_NAME     = "ToolBoxV2"
$REGISTRY_API         = "https://registry.simplecore.app/api/v1"
$GITHUB_REPO          = "MarkinHaus/ToolBoxV2"
$GITHUB_RAW           = "https://raw.githubusercontent.com/$GITHUB_REPO/master"
$MIN_DISK_MB          = 300
$FEATURES_IMMUTABLE   = "mini core"
$MODULES_OPTIONAL    = @("cli","web","desktop","isaa","exotic")

# ── Colors / Logging ─────────────────────────────────────────
# NOTE: all human + JSON log output goes through Write-Host (information
# stream), so stdout stays clean for piped/JSON consumers — parity with the
# >&2 redirects fixed in installer.sh (fd2707bb).
function Log   { param($m) Write-Host "[✓] $m" -ForegroundColor Green }
function Info  { param($m) Write-Host "[→] $m" -ForegroundColor Cyan }
function Warn  { param($m) Write-Host "[!] $m" -ForegroundColor Yellow; JLog "warn" "" "warn" $m }
function Fail  { param($m) Write-Host "[✗] $m" -ForegroundColor Red; JLog "error" "" "fail" $m; exit 1 }
function Ask   { param($m) Write-Host "[?] $m" -ForegroundColor Magenta -NoNewline }
function Step  { param($m) Write-Host "`n── $m ──────────────────────────────────" -ForegroundColor Blue }
# JSON-Lines protocol (same as installer.sh): {"type":"progress"|"error"|"log"|"done",
# phase, step, status, msg, pct 0..100, progress 0..1}. [Console]::Out bypasses the
# pipeline, so `$v = Phase-Install` never captures protocol lines.
function JLog  { param($phase, $step, $status, $msg, $pct = 0)
    if ($JsonOutput) {
        $type = switch ($status) { "error" { "error" } "fail" { "error" } "warn" { "log" } default { "progress" } }
        $ts = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
        $obj = [ordered]@{ type=$type; ts=$ts; phase=$phase; step=$step; status=$status; msg="$msg"; pct=$pct; progress=[math]::Round($pct / 100, 2) }
        [Console]::Out.WriteLine(($obj | ConvertTo-Json -Compress))
    }
}
function JDone { param($version, $path, $prof)
    if ($JsonOutput) {
        $obj = [ordered]@{ type="done"; version="$version"; path="$path"; profile="$prof"; progress=1 }
        [Console]::Out.WriteLine(($obj | ConvertTo-Json -Compress))
    }
}
function DryRun { if ($DryRun) { Warn "[dry-run] $args"; return $true } else { return $false } }

# ── Global State ─────────────────────────────────────────────
$ARCH             = if ([System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -eq "Arm64") { "arm64" } else { "x86_64" }
$INSTALL_MODE     = $Mode
$SOURCE_FROM      = "git"
$SOURCE_BRANCH    = $Branch
$TB_VERSION_TARGET = $Version
$INSTALL_PATH     = $Path
$ENVIRONMENT      = "development"
$INSTANCE_ID      = "tbv2_main"
$FEATURES         = "core cli"
$script:TbLanguage = ""       # StrictMode default: only a config sets it
$script:tbFeaturesCfg = ""   # R9-BUG1: StrictMode-Default, wird evtl. von Config ueberschrieben
$OPT_NGINX        = $false
$OPT_DOCKER       = $false
$OPT_OLLAMA       = $false
$OPT_REGISTRY     = $false
$REGISTRY_URL     = $REGISTRY_API -replace "/api/v1", ""
$RUNTIME          = ""
$UV_BIN           = ""
$PYTHON_BIN       = ""
$REGISTRY_REACHABLE = $false
$ACTION           = "install"
$FOUND_INSTALL    = ""   # first existing installation seen by Phase-Discovery

if ($Uninstall) { $ACTION = "uninstall" }
if ($Update)    { $ACTION = "update" }
if ($Help) {
    Write-Host @"
Usage: .\tbInstaller.ps1 [options]
  -Mode <mode>      native | uv | docker | source
  -Path <dir>       Custom install directory
  -Config <file>    Load install config from YAML
  -Branch <branch>  Git branch (source mode only, default: master)
  -Source <src>     github | registry (source mode)
  -Version <ver>    nightly | latest | x.x.x
  -JsonOutput       Emit JSON progress lines
  -DryRun           Show actions without executing
  -Update           Update existing installation
  -Uninstall        Remove ToolBoxV2
"@
    exit 0
}

# ============================================================
# HELPERS
# ============================================================
function Get-DefaultPath {
    return "$env:LOCALAPPDATA\toolboxv2"
}

function Get-BinDir {
    return "$env:LOCALAPPDATA\Microsoft\WindowsApps"
}

function Get-YamlField {
    param([string]$File, [string]$Key, [string]$Default = "")
    if (-not (Test-Path $File)) { return $Default }
    $line = Select-String -Path $File -Pattern "^${Key}:" | Select-Object -First 1
    if ($line) {
        $val = ($line.Line -split ":", 2)[1].Trim().Trim('"').Trim("'")
        return $val
    }
    return $Default
}

function Confirm-User {
    param([string]$Msg, [string]$Default = "y")
    $prompt = if ($Default -eq "y") { "[Y/n]" } else { "[y/N]" }
    Ask "$Msg $prompt : "
    $reply = Read-Host
    if ([string]::IsNullOrEmpty($reply)) { $reply = $Default }
    return $reply -match "^[Yy]"
}

function Prompt-Default {
    param([string]$Msg, [string]$Default)
    Ask "$Msg (default: $Default) : "
    $reply = Read-Host
    if ([string]::IsNullOrEmpty($reply)) { return $Default }
    return $reply
}

function Check-DiskSpace {
    param([string]$DirPath)
    $drive = [System.IO.Path]::GetPathRoot($DirPath)
    $disk = Get-PSDrive -Name ($drive.TrimEnd(":\\")) -ErrorAction SilentlyContinue
    if ($disk -and ($disk.Free / 1MB) -lt $MIN_DISK_MB) {
        Fail "Not enough disk space (need ${MIN_DISK_MB}MB)"
    }
}

function Download-File {
    param([string]$Url, [string]$Dest)
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $wc = New-Object System.Net.WebClient
    $wc.DownloadFile($Url, $Dest)
}

function Invoke-RegistryGet {
    param([string]$Path)
    try {
        return Invoke-RestMethod -Uri "${REGISTRY_API}${Path}" -TimeoutSec 5 -ErrorAction Stop | ConvertTo-Json -Depth 5
    } catch { return "" }
}

# ============================================================
# PHASE 0 — DISCOVERY
# ============================================================
function Phase-Discovery {
    Step "Phase 0 — Discovery"
    Info "Platform: windows/$ARCH"

    $scanPaths = @(
        "$env:LOCALAPPDATA\toolboxv2",
        "$env:APPDATA\toolboxv2",
        "C:\toolboxv2",
        $env:TB_HOME,
        $env:TOOLBOX_HOME   # legacy (< 0.1.29): only to find old installs
    ) | Where-Object { $_ -and $_ -ne "" }

    $foundInstalls = @()
    foreach ($p in $scanPaths) {
        if (Test-Path "$p\install.manifest") { $foundInstalls += $p }
    }

    # Check PATH for tb binary
    $tbCmd = Get-Command tb -ErrorAction SilentlyContinue
    if ($tbCmd) {
        Info "Existing 'tb' binary found: $($tbCmd.Source)"
        $foundInstalls += [System.IO.Path]::GetDirectoryName([System.IO.Path]::GetDirectoryName($tbCmd.Source))
    }

    # Check Docker (daemon down must not abort discovery - PS 7.4 NativeCommandError guard)
    if (Get-Command docker -ErrorAction SilentlyContinue) {
        try {
            $imgs = (docker images --format "{{.Repository}}:{{.Tag}}" 2>$null | Out-String) | Select-String "toolboxv2"
            if ($imgs) { Info "Docker TB image(s): $imgs" }
        } catch { }
    }

    if ($foundInstalls.Count -gt 0) {
        $script:FOUND_INSTALL = $foundInstalls[0]
        Write-Host ""
        Warn "Existing ToolBoxV2 installation(s) found:"
        foreach ($p in $foundInstalls) {
            $ver  = Get-YamlField "$p\install.manifest" "tb_version" "unknown"
            $mode = Get-YamlField "$p\install.manifest" "install_mode" "unknown"
            Write-Host "  $p  ($mode, v$ver)"
        }
        Write-Host ""
        if ($ACTION -eq "install") {
            if ($AssumeYes -eq "yes") {
                # R9-BUG2: expliziter -Path gewinnt; nur ohne -Path auf bestehende Installation updaten
                if ($INSTALL_PATH) {
                    Info "assume=yes with explicit -Path -> fresh install at $INSTALL_PATH"
                } else {
                    $script:ACTION       = "update"
                    $script:INSTALL_PATH = $foundInstalls[0]
                    Info "assume=yes -> updating existing installation at $INSTALL_PATH"
                }
            } else {
                if (Confirm-User "Update existing installation?") {
                    $script:ACTION       = "update"
                    $script:INSTALL_PATH = $foundInstalls[0]
                } else {
                    if (-not (Confirm-User "Install fresh alongside?")) { Fail "Aborted." }
                }
            }
        }
    } else {
        Info "No existing installation found — fresh install"
    }
}

# ============================================================
# PHASE 1 — CONFIG
# ============================================================
function Phase-Config {
    Step "Phase 1 — Configuration"

    if (-not $Config -and (Test-Path "tb-install.yaml")) {
        $script:Config = "tb-install.yaml"
        Info "Found tb-install.yaml in current directory"
    }

    if ($Config) {
        if (-not (Test-Path $Config)) { Fail "Config file not found: $Config" }
        Info "Loading config: $Config"
        if (-not $INSTALL_MODE)  { $script:INSTALL_MODE  = Get-YamlField $Config "install_mode" "" }
        if (-not $INSTALL_PATH)  { $script:INSTALL_PATH  = Get-YamlField $Config "install_path" "" }
        if (-not $TB_VERSION_TARGET) { $script:TB_VERSION_TARGET = Get-YamlField $Config "tb_version" "" }
        $script:SOURCE_FROM   = Get-YamlField $Config "source_from"   "git"
        $script:SOURCE_BRANCH = Get-YamlField $Config "source_branch" "master"
        $script:ENVIRONMENT   = Get-YamlField $Config "environment"   "development"
        $script:INSTANCE_ID   = Get-YamlField $Config "instance_id"   "tbv2_main"
        $script:OPT_NGINX     = (Get-YamlField $Config "optional.nginx"           "false") -eq "true"
        $script:OPT_DOCKER    = (Get-YamlField $Config "optional.docker_runtime"  "false") -eq "true"
        $script:OPT_OLLAMA    = (Get-YamlField $Config "optional.ollama"          "false") -eq "true"
        $script:OPT_REGISTRY  = (Get-YamlField $Config "optional.registry"        "false") -eq "true"
        if (-not $AssumeYes)  { $script:AssumeYes = Get-YamlField $Config "assume" "" }   # yes|no|""(ask)
        if (-not $TbProfile)  { $script:TbProfile = Get-YamlField $Config "profile" "" }
        if (-not $Ui)         { $script:Ui        = Get-YamlField $Config "ui" "" }
        if (-not $Autostart)  { $script:Autostart = Get-YamlField $Config "autostart" "" }
        $script:TbLanguage = Get-YamlField $Config "language" ""   # de | en -> manifest app.language
        # T5/F1: Config-Schluessel tb_features (kommagetrennt) ueberschreibt FEATURES
        $script:tbFeaturesCfg = ""
        if ($Config) { $script:tbFeaturesCfg = Get-YamlField $Config "tb_features" "" }
        if ($script:tbFeaturesCfg) { $script:FEATURES = ($script:tbFeaturesCfg -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ }) -join " " }
        $script:AssumeYes     = $AssumeYes
    }

    # B3-R9: kein Pfad angegeben -> Default wie installer.sh (os_default_path)
    if (-not $INSTALL_PATH) {
        $script:INSTALL_PATH = Join-Path $env:LOCALAPPDATA "toolboxv2"
        Info "No install path given - using default: $INSTALL_PATH"
    }

    # 1. Install path
    Info "Checking install path: $INSTALL_PATH"
    Check-DiskSpace $INSTALL_PATH
    try {
        New-Item -ItemType Directory -Path $INSTALL_PATH -Force | Out-Null
        $testFile = "$INSTALL_PATH\.tb_write_test"
        [System.IO.File]::WriteAllText($testFile, "test")
        Remove-Item $testFile -Force
    } catch {
        $script:INSTALL_PATH = Prompt-Default "Path not writable. Enter writable path" "$env:LOCALAPPDATA\toolboxv2"
        New-Item -ItemType Directory -Path $INSTALL_PATH -Force | Out-Null
    }
    Log "Install path OK: $INSTALL_PATH"

    # 2. Network
    Info "Checking network..."
    try {
        Invoke-WebRequest -Uri "https://1.1.1.1" -TimeoutSec 3 -UseBasicParsing | Out-Null
    } catch {
        try { Invoke-WebRequest -Uri "https://github.com" -TimeoutSec 3 -UseBasicParsing | Out-Null }
        catch { Fail "No network connectivity. Installer requires internet access." }
    }
    Log "Network OK"

    # 3. Registry
    Info "Checking registry..."
    try {
        $health = Invoke-RestMethod -Uri "$REGISTRY_API/health" -TimeoutSec 5 -ErrorAction Stop
        if ($health.status -eq "healthy") {
            $script:REGISTRY_REACHABLE = $true
            Log "Registry OK"
        }
    } catch {
        Warn "Registry unreachable — using GitHub Releases as fallback"
    }

    # 4. Runtime
    if ($INSTALL_MODE -eq "native" -or $INSTALL_MODE -eq "docker") {
        $script:RUNTIME = "none"
        Log "Runtime: none required for $INSTALL_MODE mode"
    } else {
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
        # uv bundled with the Tauri app (sidecar) wins: no download, no PATH luck
        if ($env:TB_UV_BIN -and (Test-Path $env:TB_UV_BIN)) {
            # Copy into the install dir: tb.cmd/updates must not depend on the app bundle.
            $script:UV_BIN = $env:TB_UV_BIN
            if (-not (DryRun "copy bundled uv")) {
                New-Item -ItemType Directory -Path "$INSTALL_PATH\bin" -Force | Out-Null
                Copy-Item $env:TB_UV_BIN "$INSTALL_PATH\bin\uv.exe" -Force
                $script:UV_BIN = "$INSTALL_PATH\bin\uv.exe"
            }
            $script:RUNTIME = "uv"
            Log "Runtime: bundled uv at $UV_BIN"
        } elseif ($uvCmd) {
            $script:UV_BIN  = $uvCmd.Source
            $script:RUNTIME = "uv"
            Log "Runtime: uv found at $UV_BIN"
        } else {
            # Try Python 3.11+
            foreach ($py in @("python3.13","python3.12","python3.11","python3","python")) {
                $pyCmd = Get-Command $py -ErrorAction SilentlyContinue
                if ($pyCmd) {
                    $pyver = & $py -c "import sys; print(sys.version_info >= (3,11))" 2>$null
                    if ($pyver -eq "True") {
                        $script:PYTHON_BIN = $pyCmd.Source
                        $script:RUNTIME    = "venv"
                        Log "Runtime: Python found at $PYTHON_BIN (venv fallback)"
                        break
                    }
                }
            }

            if (-not $RUNTIME -and (DryRun "bootstrap uv")) {
                $script:UV_BIN = "uv"; $script:RUNTIME = "uv"
            } elseif (-not $RUNTIME) {
                Info "No runtime found — bootstrapping uv..."
                Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression
                $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
                if (-not $uvCmd) { Fail "uv bootstrap failed. Install manually: https://docs.astral.sh/uv/" }
                $script:UV_BIN  = $uvCmd.Source
                $script:RUNTIME = "uv"
                Log "Runtime: uv bootstrapped"
            }
        }
    }

    # 5. Optional tools
    Check-Optional "docker"  $OPT_DOCKER  "Docker runtime"
    Check-Optional "nginx"   $OPT_NGINX   "nginx"
    Check-Optional "ollama"  $OPT_OLLAMA  "Ollama (LLM)"
}

function Check-Optional {
    param([string]$Name, [bool]$CfgVal, [string]$Label)
    $present = [bool](Get-Command $Name -ErrorAction SilentlyContinue)
    if ($CfgVal) {
        if ($present) { Log "$Label already installed" }
        else { Install-Optional $Name }
    } elseif (-not $present) {
        if ($AssumeYes -eq "yes") { Warn "$Label not found — skipped (assume=yes)" }
        elseif (Confirm-User "$Label not found. Install it?") { Install-Optional $Name }
    } else {
        Log "$Label found"
    }
}

function Install-Optional {
    param([string]$Name)
    switch ($Name) {
        "docker"  { Start-Process "https://www.docker.com/products/docker-desktop" }
        "ollama"  { Invoke-RestMethod "https://ollama.ai/install.ps1" | Invoke-Expression }
        default   { Warn "Please install $Name manually" }
    }
}

# ============================================================
# PHASE 2 — PRE-FLIGHT (placeholder — checks live in Phase-Config)
# ============================================================
function Phase-Preflight {
    Step "Phase 2 — Pre-flight Checks"
}

# ============================================================
# USER PROMPTS (mode / source / features / path)
# ============================================================
function Invoke-InteractiveConfig {
    # Install mode
    if (-not $INSTALL_MODE) {
        Write-Host ""
        Write-Host "  Select install mode:"
        Write-Host "  1) native   — Single binary, no Python required (recommended)"
        Write-Host "  2) uv       — Python package via uv tool"
        Write-Host "  3) docker   — Containerized, isolated"
        Write-Host "  4) source   — Full source from Git or Registry"
        Ask "Mode [1-4] (default: 1) : "
        $choice = Read-Host
        $script:INSTALL_MODE = switch ($choice) {
            "2" { "uv" }; "3" { "docker" }; "4" { "source" }; default { "native" }
        }
    }

    if ($INSTALL_MODE -eq "source" -and -not $SOURCE_FROM) {
        Write-Host "  1) git      — Clone from GitHub"
        Write-Host "  2) registry — Download release tarball"
        Ask "Source [1-2] (default: 1) : "
        $sc = Read-Host
        $script:SOURCE_FROM = if ($sc -eq "2") { "registry" } else { "git" }
    }

    # Features
    Write-Host ""
    Write-Host "  Included (always): mini core"
    $selFeatures = $FEATURES
    if ($AssumeYes -eq "yes" -and -not $script:tbFeaturesCfg) {
        # R3: non-interactive ohne tb_features in Config -> bekannte Module aktivieren
        foreach ($feat in $MODULES_OPTIONAL) {
            if ($selFeatures -notmatch "\b${feat}\b") { $selFeatures += " $feat" }
        }
    }
    foreach ($feat in $MODULES_OPTIONAL) {
        if ($AssumeYes -eq "yes") { break }
        $currently = if ($selFeatures -match "\b${feat}\b") { "yes" } else { "no" }
        $def = if ($currently -eq "yes") { "y" } else { "n" }
        if (Confirm-User "  Enable ${feat}? [currently: $currently]" $def) {
            if ($selFeatures -notmatch "\b${feat}\b") { $selFeatures += " $feat" }
        } else {
            $selFeatures = ($selFeatures -split " " | Where-Object { $_ -ne $feat }) -join " "
        }
    }
    $script:FEATURES = $selFeatures.Trim()

    # Tray icon (tb_core/tray): only where there is a desktop
    if ([Environment]::UserInteractive -and -not $env:SSH_CONNECTION -and $TbProfile -ne "server" -and $INSTALL_MODE -ne "docker") {
        if ($FEATURES -notmatch "\b(desktop|tray)\b") {
            # an exact list in the config stays as it is, unless the config asks for the start after login
            if ($script:tbFeaturesCfg -and $Autostart -ne "yes") { $script:Autostart = "no" }
            else { $script:FEATURES = "$FEATURES tray" }
        }
        if (-not $Autostart) {
            $script:Autostart = if ($AssumeYes) { $AssumeYes }
                                elseif (Confirm-User "Start the ToolBox and its tray icon after login?" "y") { "yes" } else { "no" }
        }
        Log "Start after login: $Autostart"
    } else {
        $script:Autostart = "no"
    }

    if ($AssumeYes -eq "yes") {
        if (-not $ENVIRONMENT -or $ENVIRONMENT -eq "development") { $script:ENVIRONMENT = "production" }
    } else {
        $script:ENVIRONMENT = Prompt-Default "Environment (development|production|staging)" $ENVIRONMENT
    }

    if (-not $INSTALL_PATH -and $AssumeYes -ne "yes") {
        # R3: non-interactive (assume: yes) frägt keine Pfade
        $default = Get-DefaultPath
        Ask "Custom install path? Leave empty for default ($default) : "
        $cp = Read-Host
        $script:INSTALL_PATH = if ($cp) { $cp } else { $default }
    }

    Log "Mode: $INSTALL_MODE$(if ($SOURCE_FROM) { " ($SOURCE_FROM)" })"
    Log "Path: $INSTALL_PATH"
    Log "Env:  $ENVIRONMENT"
    Log "Modules: $FEATURES_IMMUTABLE $FEATURES"
}

# ============================================================
# PHASE 3 — INSTALL
# ============================================================
function Phase-Install {
    Step "Phase 3 — Install ($INSTALL_MODE)"
    foreach ($d in @("bin",".data",".config","logs")) {
        New-Item -ItemType Directory -Path "$INSTALL_PATH\$d" -Force | Out-Null
    }

    switch ($INSTALL_MODE) {
        "native"  { return Install-Native }
        "uv"      { return Install-Uv }
        "docker"  { return Install-Docker }
        "source"  { return Install-Source }
    }
}

function Get-VersionAndUrl {
    $platform = "windows"
    $archTag  = if ($ARCH -eq "x86_64") { "x64" } else { "arm64" }
    $fname    = "toolbox-$platform-$archTag.exe"

    # Source priority: -Source flag > registry (if reachable) > github
    $useGithub = $false
    if ($SOURCE_FROM -eq "github") { $useGithub = $true }
    if (-not $SOURCE_FROM -and -not $REGISTRY_REACHABLE) { $useGithub = $true }

    # Registry path
    if (-not $useGithub -and $REGISTRY_REACHABLE) {
        try {
            $verPath = "/artifacts/$TB_ARTIFACT_NAME/latest"
            if ($TB_VERSION_TARGET -and $TB_VERSION_TARGET -ne "latest") { $verPath = "/artifacts/$TB_ARTIFACT_NAME/$TB_VERSION_TARGET" }
            $resp = Invoke-RestMethod "$REGISTRY_API$verPath?platform=$platform&architecture=$ARCH" -ErrorAction Stop
            if ($resp.url) { return @{ Version=$resp.version; Url=$resp.url; Checksum=$resp.checksum } }
        } catch { Warn "Registry lookup failed - falling back to GitHub" }
    }

    # GitHub path: nightly tag or latest release (graceful — no hard exit,
    # caller decides; parity with installer.sh fd2707bb)
    JLog "install" "resolve" "running" "Resolving version from GitHub" 10
    $tag = ""
    if ($TB_VERSION_TARGET -eq "nightly") {
        try {
            $rel = Invoke-RestMethod "https://api.github.com/repos/$GITHUB_REPO/releases/tags/nightly" -ErrorAction Stop
            $tag = $rel.tag_name
        } catch {}
    } elseif (-not $TB_VERSION_TARGET -or $TB_VERSION_TARGET -eq "latest") {
        try {
            $rel = Invoke-RestMethod "https://api.github.com/repos/$GITHUB_REPO/releases/latest" -ErrorAction Stop
            $tag = $rel.tag_name
        } catch {}
    } else {
        $tag = $TB_VERSION_TARGET
    }
    if (-not $tag) {
        JLog "install" "resolve" "error" "Could not determine release tag (version=$TB_VERSION_TARGET)" 10
        return @{ Version=""; Url=""; Checksum="" }
    }
    $url = "https://github.com/$GITHUB_REPO/releases/download/$tag/$fname"
    JLog "install" "resolve" "done" "Resolved: v$tag" 20
    return @{ Version=($tag -replace "^v",""); Url=$url; Checksum="" }
}

function Add-BinToPath {
    param([string]$BinDir)
    $currentPath = [System.Environment]::GetEnvironmentVariable("PATH", "User")
    if ($currentPath -notlike "*$BinDir*") {
        [System.Environment]::SetEnvironmentVariable("PATH", "$BinDir;$currentPath", "User")
        $env:PATH = "$BinDir;$env:PATH"
        Log "Added $BinDir to user PATH"
    }
}

function Install-Native {
    Info "Fetching latest binary..."
    $info = Get-VersionAndUrl
    if (-not $info.Url) { Fail "Could not determine download URL" }
    Info "Downloading ToolBoxV2 v$($info.Version)..."
    $dest = "$INSTALL_PATH\bin\tb.exe"
    Download-File $info.Url $dest

    if ($info.Checksum) {
        $actual = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
        if ($actual -ne $info.Checksum.ToLower()) { Fail "Checksum mismatch — download may be corrupted" }
        Log "Checksum verified"
    }

    # Binary smoke test — catch corrupt/incompatible downloads early
    # (parity: GLIBC guard in installer.sh fd2707bb)
    $probe = $null
    try { $probe = (& $dest --version 2>&1 | Out-String).Trim() } catch { $probe = $null }
    if (-not $probe) {
        Warn "Binary smoke test failed — download may be corrupt or blocked"
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
        if ($uvCmd) {
            Warn "Falling back to uv mode"
            Remove-Item $dest -Force -ErrorAction SilentlyContinue
            $script:INSTALL_MODE = "uv"
            $script:RUNTIME      = "uv"
            $script:UV_BIN       = $uvCmd.Source
            return Install-Uv
        }
        Fail "Binary not runnable and no uv available. Run with -Mode uv."
    }

    Add-BinToPath "$INSTALL_PATH\bin"

    Log "Binary installed: $dest"
    return $info.Version
}

# T5/F2: Paket-Spezifikation; mit TB_WHEEL (existierende .whl) als PEP-508-Direct-Reference
function Get-PkgSpec {
    $extras = ($FEATURES -split " " | Where-Object { $_ -notmatch "^(core|mini)$" }) -join ","
    $base = if ($extras) { "ToolBoxV2[$extras]" } else { "ToolBoxV2" }
    if ($env:TB_WHEEL -and (Test-Path $env:TB_WHEEL)) {
        $wheelUri = ([System.Uri](Resolve-Path $env:TB_WHEEL).Path).AbsoluteUri
        return "$base @ $wheelUri"
    }
    return $base
}

function Install-Uv {
    Info "Installing via uv tool..."
    $pkg = Get-PkgSpec

    # Pin uv tool dirs to install path (parity: installer.sh fd2707bb)
    $env:UV_TOOL_DIR     = "$INSTALL_PATH\uv-tools"
    $env:UV_TOOL_BIN_DIR = "$INSTALL_PATH\bin"
    New-Item -ItemType Directory -Path $env:UV_TOOL_DIR, $env:UV_TOOL_BIN_DIR -Force | Out-Null
    # Out-Host: uv output must not leak into the pipeline ($tbVersion = Phase-Install)
    & $UV_BIN tool install $pkg --force | Out-Host
    if ($LASTEXITCODE -ne 0) { Fail "uv tool install failed (pkg=$pkg)" }
    Log "Installed: $pkg via uv"

    Add-BinToPath "$INSTALL_PATH\bin" | Out-Null

    # Version straight from uv (tb --version needs a booted app)
    $uvOut = & cmd /c "`"$UV_BIN`" tool list 2>&1"   # IB2: stderr-merge; Zeilen-Array (kein Out-String: ^-Regex je Zeile)
    $line = $uvOut | Where-Object { $_ -match '^toolboxv2\s+v?([\d\.]+)' } | Select-Object -First 1
    if ($line -and ($line -match '^toolboxv2\s+v?([\d\.]+)')) { return $Matches[1] }
    return "unknown"
}

function Install-Venv {
    Info "Installing via pip/venv..."
    $venvPath = "$INSTALL_PATH\.venv"
    & $PYTHON_BIN -m venv $venvPath
    $pip = "$venvPath\Scripts\pip.exe"
    & $pip install --upgrade pip -q
    $pkg = Get-PkgSpec
    & $pip install $pkg -q

    # Write wrapper
    $wrapper = "$INSTALL_PATH\bin\tb.cmd"
    "@echo off`n`"$venvPath\Scripts\tb.exe`" %*" | Set-Content $wrapper
    Log "Installed: $pkg via venv"
    return "unknown"
}

function Install-Docker {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { Fail "Docker not found" }
    $image = "ghcr.io/markinhaus/toolboxv2:latest"
    Info "Pulling Docker image: $image"
    docker pull $image
    $wrapper = "$INSTALL_PATH\bin\tb.cmd"
    "@echo off`ndocker run --rm -it -v `"$INSTALL_PATH\.data:/data`" -e TB_HOME=/data $image %*" | Set-Content $wrapper
    Log "Docker wrapper installed"
    return "latest"
}

function Install-Source {
    Info "Installing from source ($SOURCE_FROM)..."
    $srcDir = "$INSTALL_PATH\src"

    if ($SOURCE_FROM -eq "git") {
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail "git not found" }
        if (Test-Path "$srcDir\.git") {
            git -C $srcDir fetch origin
            git -C $srcDir checkout $SOURCE_BRANCH
            git -C $srcDir pull origin $SOURCE_BRANCH
        } else {
            git clone --branch $SOURCE_BRANCH --depth 1 "https://github.com/$GITHUB_REPO.git" $srcDir
        }
    } else {
        $resp = Invoke-RestMethod "$REGISTRY_API/packages/ToolBoxV2/versions/latest/download" -ErrorAction Stop
        if (-not $resp.url) { Fail "Could not get tarball URL" }
        $tmp = "$env:TEMP\tbv2_src.zip"
        Download-File $resp.url $tmp
        Expand-Archive $tmp $srcDir -Force
        Remove-Item $tmp
    }

    Push-Location $srcDir
    if ($RUNTIME -eq "uv") {
        $extras = ($FEATURES -split " " | Where-Object { $_ -notmatch "^(core|mini)$" }) -join ","
        if ($extras) { & $UV_BIN sync --extra $extras } else { & $UV_BIN sync }
        "@echo off`ncd /d `"$srcDir`" && `"$UV_BIN`" run tb %*" | Set-Content "$INSTALL_PATH\bin\tb.cmd"
    } else {
        & $PYTHON_BIN -m venv "$srcDir\.venv"
        $featCsv = ($FEATURES -split " ") -join ","
        & "$srcDir\.venv\Scripts\pip.exe" install -e ".[$featCsv]" -q
        "@echo off`n`"$srcDir\.venv\Scripts\tb.exe`" %*" | Set-Content "$INSTALL_PATH\bin\tb.cmd"
    }
    Pop-Location

    $ver = (& cmd /c "`"$INSTALL_PATH\bin\tb.cmd`" --version 2>&1") -replace "[^\d\.]","" | Where-Object { $_ } | Select-Object -First 1
    $result = "dev"
    if ($ver) { $result = $ver }
    return $result
}

# ============================================================
# PHASE 4 — MANIFESTS & ENV
# ============================================================
function Phase-WriteManifests {
    param([string]$TbVersion)
    Step "Phase 4 — Writing Manifests & Env"

    $timestamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    $optInstalled = @()
    if ($OPT_NGINX)    { $optInstalled += "nginx" }
    if ($OPT_DOCKER)   { $optInstalled += "docker" }
    if ($OPT_OLLAMA)   { $optInstalled += "ollama" }
    if ($OPT_REGISTRY) { $optInstalled += "registry" }

    # Build id of the installed core (sha256 of the bundled wheel, handed in by
    # the Tauri app as TB_CORE_BUILD). Read BEFORE the manifest is rewritten.
    $coreBuild = $env:TB_CORE_BUILD
    if (-not $coreBuild) { $coreBuild = Get-YamlField "$INSTALL_PATH\install.manifest" "core_build" "" }

    @"
installer_version: "$INSTALLER_VERSION"
installed_at: "$timestamp"
install_mode: "$INSTALL_MODE"
source_from: "$SOURCE_FROM"
source_branch: "$SOURCE_BRANCH"
tb_version: "$TbVersion"
core_build: "$coreBuild"
toolbox_home: "$INSTALL_PATH"
bin_path: "$INSTALL_PATH\bin\tb.exe"
src_path: "$INSTALL_PATH\src"
venv_path: "$INSTALL_PATH\.venv"
runtime: "$RUNTIME"
python_path: "$PYTHON_BIN"
uv_path: "$UV_BIN"
features: "$FEATURES_IMMUTABLE $FEATURES"
optional_installed: "$($optInstalled -join ' ')"
"@ | Set-Content "$INSTALL_PATH\install.manifest"
    Log "Written: $INSTALL_PATH\install.manifest"

    # tb-manifest.yaml: created by 'tb -init <profile>' (T3), not by the installer.

    $envFile = "$INSTALL_PATH\.env"
    if (-not (Test-Path $envFile)) {
        @"
# ToolBoxV2 Environment - generated by installer (ASCII only: dotenv reads utf-8)
# TB_HOME is never set here: the install dir is found via install.manifest.
TB_ENV=$ENVIRONMENT
TOOLBOXV2_BASE=localhost
TOOLBOXV2_BASE_PORT=8000
MINIO_ENDPOINT=
MINIO_ACCESS_KEY=
MINIO_SECRET_KEY=
"@ | Set-Content $envFile
        Log "Written: $envFile"
    }

    # TB_HOME is NOT set in the user environment: the install is found through
    # install.manifest, and a global TB_HOME would also redirect a source
    # checkout (dev). Remove the legacy TOOLBOX_HOME of older installers.
    if ([System.Environment]::GetEnvironmentVariable("TOOLBOX_HOME", "User")) {
        [System.Environment]::SetEnvironmentVariable("TOOLBOX_HOME", $null, "User")
        Log "Removed legacy TOOLBOX_HOME from user environment"
    }
}

# ============================================================
# UPDATE
# ============================================================
# `tb tray <args>` of this installation; only where the tray of tb_core/tray has run (older ones have no such commands).
function Invoke-InstalledTray {
    param([string]$TrayArgs)
    $data = Get-YamlField "$INSTALL_PATH\install.manifest" "toolbox_home" $INSTALL_PATH
    $tb = @("$INSTALL_PATH\bin\tb.exe", "$INSTALL_PATH\Scripts\tb.exe", "$env:LOCALAPPDATA\toolboxv2\bin\tb.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $tb -or -not (Test-Path "$data\.info\tray.lock")) { return "" }
    $before = $env:TB_HOME
    $env:TB_HOME = $data
    try { return (& cmd /c "`"$tb`" tray $TrayArgs 2>&1" | Out-String) } finally { $env:TB_HOME = $before }
}

function Action-Update {
    Step "Update"
    $manifest = "$INSTALL_PATH\install.manifest"
    if (-not (Test-Path $manifest)) { Fail "No install.manifest found at $INSTALL_PATH" }
    $script:INSTALL_MODE  = Get-YamlField $manifest "install_mode"
    $script:RUNTIME       = Get-YamlField $manifest "runtime"
    $script:UV_BIN        = Get-YamlField $manifest "uv_path"
    $script:PYTHON_BIN    = Get-YamlField $manifest "python_path"
    # Windows locks the files of a running program: the icon has to go before they are replaced
    $icon = (Invoke-InstalledTray "status --json") -match '"icon": \{"running": true'
    if ($icon) { Invoke-InstalledTray "stop" | Write-Host }

    switch ($INSTALL_MODE) {
        "native"  { $v = Install-Native; Phase-WriteManifests $v }
        "uv"      {
            if ($env:TB_WHEEL -and (Test-Path $env:TB_WHEEL)) {
                # Keep what the installation was made with: the one manifest writer
                # (Phase-WriteManifests) rewrites the file from these variables.
                $script:SOURCE_FROM   = Get-YamlField $manifest "source_from" $SOURCE_FROM
                $script:SOURCE_BRANCH = Get-YamlField $manifest "source_branch" $SOURCE_BRANCH
                $script:FEATURES = ((Get-YamlField $manifest "features" "core cli") -split " " |
                    Where-Object { $_ -and ($_ -notmatch "^(core|mini)$") }) -join " "
                $optInstalled = (Get-YamlField $manifest "optional_installed" "") -split " "
                if ($optInstalled -contains "nginx")    { $script:OPT_NGINX    = $true }
                if ($optInstalled -contains "docker")   { $script:OPT_DOCKER   = $true }
                if ($optInstalled -contains "ollama")   { $script:OPT_OLLAMA   = $true }
                if ($optInstalled -contains "registry") { $script:OPT_REGISTRY = $true }
                $v = Install-Uv
                Phase-WriteManifests $v
                Log "Updated via uv from wheel"
                JDone $v $INSTALL_PATH ""
            } else {
                $env:UV_TOOL_DIR     = "$INSTALL_PATH\uv-tools"
                $env:UV_TOOL_BIN_DIR = "$INSTALL_PATH\bin"
                & $UV_BIN tool upgrade ToolBoxV2; Log "Updated via uv"
            }
        }
        "docker"  { docker pull ghcr.io/markinhaus/toolboxv2:latest; Log "Updated Docker image" }
        "source"  {
            $script:SOURCE_FROM   = Get-YamlField $manifest "source_from" "git"
            $script:SOURCE_BRANCH = Get-YamlField $manifest "source_branch" "master"
            $script:FEATURES      = Get-YamlField $manifest "features" "core cli"
            Install-Source
            Log "Updated from source"
        }
    }
    if ($icon) { Invoke-InstalledTray "start" | Write-Host }
}

# ============================================================
# UNINSTALL
# ============================================================
function Action-Uninstall {
    Step "Uninstall"
    $manifest = "$INSTALL_PATH\install.manifest"
    if (-not (Test-Path $manifest)) { Fail "No install.manifest found" }

    $mode     = Get-YamlField $manifest "install_mode"
    $homePath = Get-YamlField $manifest "toolbox_home"

    Warn "This will remove ToolBoxV2 from: $homePath"
    if (-not (Confirm-User "Continue with uninstall?")) { Fail "Aborted." }

    Invoke-InstalledTray "autostart off" | Write-Host
    Invoke-InstalledTray "quit --yes" | Write-Host

    switch ($mode) {
        "docker" {
            docker rm -f toolboxv2 2>$null
            docker rmi ghcr.io/markinhaus/toolboxv2:latest 2>$null
        }
        "uv"     {
            $uv = Get-YamlField $manifest "uv_path"
            $env:UV_TOOL_DIR     = "$INSTALL_PATH\uv-tools"      # as at the installation, else uv looks at the tools of the person
            $env:UV_TOOL_BIN_DIR = "$INSTALL_PATH\bin"
            if ($uv) { & cmd /c "`"$uv`" tool uninstall ToolBoxV2 2>&1" | Out-String | Write-Host }
        }
    }

    # Remove from PATH
    $currentPath = [System.Environment]::GetEnvironmentVariable("PATH", "User")
    $binDir = "$homePath\bin"
    $newPath = ($currentPath -split ";" | Where-Object { $_ -ne $binDir }) -join ";"
    [System.Environment]::SetEnvironmentVariable("PATH", $newPath, "User")
    [System.Environment]::SetEnvironmentVariable("TOOLBOX_HOME", $null, "User")

    if (Confirm-User "Remove all data and config in ${homePath}? (IRREVERSIBLE)" "n") {
        Remove-Item -Path $homePath -Recurse -Force
    }
    Log "Uninstall complete"
}

# ============================================================
# SUMMARY
# ============================================================
function Print-Summary {
    param([string]$TbVersion)
    Write-Host ""
    Write-Host "╔══════════════════════════════════════════════════╗" -ForegroundColor Green
    Write-Host "║   ToolBoxV2 v$TbVersion installed successfully" -ForegroundColor Green
    Write-Host "╚══════════════════════════════════════════════════╝" -ForegroundColor Green
    Write-Host ""
    Write-Host "  Home:     $INSTALL_PATH"
    Write-Host "  Mode:     $INSTALL_MODE"
    Write-Host "  Runtime:  $RUNTIME"
    Write-Host "  Modules: $FEATURES_IMMUTABLE $FEATURES"
    Write-Host ""
    Write-Host "  Next steps:" -ForegroundColor Cyan
    Write-Host "  1. Restart terminal (PATH updated)"
    Write-Host "  2. First run:    tb"
    Write-Host "  3. Check status: tb status"
    Write-Host ""
}

# ============================================================
# MAIN
# ============================================================
Write-Host ""
Write-Host "  ╔════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "  ║     ToolBoxV2 Installer v$INSTALLER_VERSION         ║" -ForegroundColor Cyan
Write-Host "  ╚════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

switch ($ACTION) {
    "install" {
        JLog "discovery" "start" "running" "Detecting system" 2
        Phase-Discovery
        JLog "config" "start" "running" "Loading configuration" 4
        Phase-Config
        Invoke-InteractiveConfig
        JLog "preflight" "start" "running" "Checking prerequisites" 6
        Phase-Preflight
        JLog "install" "start" "running" "Installing ToolBoxV2 ($INSTALL_MODE)" 8
        # -DryRun: validate only, touch nothing
        $tbVersion = if (DryRun "install ($INSTALL_MODE) -> $INSTALL_PATH") {
            "dry-run"
        } elseif ($INSTALL_MODE -eq "uv" -and $RUNTIME -eq "venv") {
            Install-Venv
        } else {
            Phase-Install
        }
        JLog "manifests" "write" "running" "Writing manifests" 85
        if (-not (DryRun "write manifests")) { Phase-WriteManifests $tbVersion }

        # Phase 5: tb access
        $tbBin = "$INSTALL_PATH\bin\tb.exe"
        if ((Test-Path $tbBin) -and -not (DryRun "tb access")) {
            JLog "install" "access" "running" "Setting up tb global access" 90
            try {
                & cmd /c "`"$tbBin`" access 2>&1" | Out-Null   # IB2: native stderr-merge (PS5.1 EAP=Stop safe)
                JLog "install" "access" "done" "tb accessible globally" 92
            } catch {
                Warn "tb access command failed - PATH fallback active"
                JLog "install" "access" "done" "tb accessible via PATH" 92
            }
        }

        Print-Summary $tbVersion
    }
    "update"    {
        JLog "discovery" "start" "running" "Detecting system" 2
        Phase-Discovery
        # -Update without -Path: the installation discovery found (one rule)
        if (-not $INSTALL_PATH) { $script:INSTALL_PATH = $script:FOUND_INSTALL }
        if (-not $INSTALL_PATH) { Fail "No installation found to update (use -Path)" }
        JLog "install" "start" "running" "Updating ToolBoxV2" 8
        Action-Update
    }
    "uninstall" { Phase-Discovery; Action-Uninstall }
}


# R14: launch.rs-Kanon-Garantie — tb.exe/tb.cmd nach %LOCALAPPDATA%\toolboxv2\bin spiegeln
# (launch.rs tb_candidates prueft genau diesen Pfad; GUI-Starts erbt nur User-PATH aus Registry)
$TB_CANON_DIR = Join-Path $env:LOCALAPPDATA "toolboxv2\bin"
try {
  New-Item -ItemType Directory -Force -Path $TB_CANON_DIR | Out-Null
  # launch.rs tb_candidates sucht NUR tb.exe (nicht .cmd!) -> pip-Exe-Shims betten den
  # absoluten Python-Pfad ein, daher funktioniert der Kopierte ueberall:
  $tbExe = Join-Path $INSTALL_PATH "Scripts\tb.exe"
  if (Test-Path $tbExe) {
    Copy-Item $tbExe (Join-Path $TB_CANON_DIR "tb.exe") -Force
    Write-Host "[R14] Kanon tb.exe: $TB_CANON_DIR\tb.exe"
  }
  $tbCmd = Join-Path $INSTALL_PATH "bin\tb.cmd"
  if (Test-Path $tbCmd) {
    Copy-Item $tbCmd (Join-Path $TB_CANON_DIR "tb.cmd") -Force
  }
  Write-Host "[R14] Kanon-Kopie: $TB_CANON_DIR\tb.cmd"
} catch { Write-Host "[R14] Kanon-Kopie fehlgeschlagen: $_" }

# Phase 6 — Onboarding hand-off (same flow as `tb` first run); after R14 so the
# canonical tb.exe exists.
if ($ACTION -eq "install" -and -not $DryRun) {
    $tbRun = @("$TB_CANON_DIR\tb.exe", "$INSTALL_PATH\Scripts\tb.exe", "$INSTALL_PATH\bin\tb.exe") |
             Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $tbRun) {
        Warn "tb not found - run 'tb' manually to finish setup"
    } else {
        if ($TbProfile) {
            JLog "onboarding" "profile" "running" "Applying profile $TbProfile" 95
            # Success = tb's JSON result {"ok": true}; older tb ignores unknown -init with exit 0.
            $initOut = (& cmd /c "`"$tbRun`" -init $TbProfile 2>&1" | Out-String)  # IB2: native stderr-merge (PS5.1 EAP=Stop safe)
            Write-Host $initOut
            if ($initOut -match '"ok":\s*true') { JLog "onboarding" "profile" "done" "Profile $TbProfile applied" 98 }
            else { Warn "Could not apply profile $TbProfile (tb too old?) - run 'tb -init onboard'" }
            if ($script:TbLanguage) {
                & cmd /c "`"$tbRun`" manifest set app.language $($script:TbLanguage) 2>&1" | Out-String | Write-Host
                if ($LASTEXITCODE -ne 0) { Warn "Could not set the language - run 'tb manifest set app.language $($script:TbLanguage)'" }
            }
        }
        if ($script:Autostart -eq "yes") {
            & cmd /c "`"$tbRun`" tray autostart on 2>&1" | Out-String | Write-Host
            if ($LASTEXITCODE -ne 0) { Warn "Could not switch on the start after login - run 'tb tray autostart on'" }
        }
        $uiMode = if ($Ui) { $Ui } elseif ($JsonOutput -or -not [Environment]::UserInteractive) { "none" } else { "cli" }
        switch ($uiMode) {
            "cli"     { if (-not $TbProfile) { & $tbRun -init onboard } }
            "browser" {
                JLog "onboarding" "ui" "running" "Opening onboarding in the browser" 99
                Start-Process -FilePath $tbRun -ArgumentList "-init","web" -WindowStyle Hidden
                Info "Onboarding opens in your browser: http://127.0.0.1:8467"
            }
            default   { }
        }
    }
}
if ($ACTION -eq "install") { JDone $tbVersion $INSTALL_PATH $TbProfile }
