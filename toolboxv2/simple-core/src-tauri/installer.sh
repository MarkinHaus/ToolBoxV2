#!/usr/bin/env bash

# ============================================================
# ToolBoxV2 Installer v1.0.0
# https://github.com/MarkinHaus/ToolBoxV2
#
# Usage:
#   curl -fsSL https://get.simplecore.app | bash
#   bash installer.sh [--config tb-install.yaml] [--mode native|uv|docker|source]
#   bash installer.sh --uninstall
#   bash installer.sh --update
# ============================================================

{  # banner is human output -> stderr (stdout may be the JSON protocol channel)
echo "**************************************************************************"
echo "***████████╗*██████╗***██████╗**██╗*********██████╗***██████╗*██╗***██╗***"
echo "***╚══██╔══╝██╔═══██╗*██╔═══██╗*██║*********██╔══██╗*██╔═══██╗*╚██╗██╔╝***"
echo "******██║***██║***██║*██║***██║*██║*********██████╔╝*██║***██║**╚███╔╝****"
echo "******██║***██║***██║*██║***██║*██║*********██╔══██╗*██║***██║**██╔██╗****"
echo "******██║***╚██████╔╝*╚██████╔╝*███████╗****██████╔╝*╚██████╔╝*██╔╝*██╗***"
echo "******╚═╝****╚═════╝***╚═════╝**╚══════╝****╚═════╝***╚═════╝**╚═╝**╚═╝***"
echo "**************************************************************************"
echo "Zero the Hero - ToolBoxV2 Core Installer"
} >&2

set -euo pipefail

# ── Constants ────────────────────────────────────────────────
INSTALLER_VERSION="1.0.0"
TB_ARTIFACT_NAME="ToolBoxV2"
REGISTRY_API="https://registry.simplecore.app/api/v1"
GITHUB_REPO="MarkinHaus/ToolBoxV2"
GITHUB_API="https://api.github.com/repos/${GITHUB_REPO}"
GITHUB_RAW="https://raw.githubusercontent.com/${GITHUB_REPO}/refs/heads/master"
MIN_DISK_MB=300
FEATURES_IMMUTABLE="mini core"
MODULES_OPTIONAL="cli web desktop isaa exotic"

# ── Colors ───────────────────────────────────────────────────
# R17: NO_COLOR respektieren, FORCE_COLOR erzwingt Farben auch am Pipe-stdout
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  R='\033[0;31m' G='\033[0;32m' Y='\033[1;33m'
  B='\033[0;34m' C='\033[0;36m' D='\033[2m' BOLD='\033[1m' NC='\033[0m'
elif [ -n "${FORCE_COLOR:-}" ]; then
  R='\033[0;31m' G='\033[0;32m' Y='\033[1;33m'
  B='\033[0;34m' C='\033[0;36m' D='\033[2m' BOLD='\033[1m' NC='\033[0m'
else
  R='' G='' Y='' B='' C='' D='' BOLD='' NC=''
fi

log()   { echo -e "${G}[✓]${NC} $*" >&2; }
info()  { echo -e "${B}[→]${NC} $*" >&2; }
warn()  { echo -e "${Y}[!]${NC} $*" >&2; }
# ── JSON-Lines protocol (GUI / Tauri) ───────────────────────
# One event per line on fd 3 = the real stdout, also inside $(...) captures.
# {"type":"progress"|"error"|"log"|"done", "phase", "step", "status", "msg",
#  "pct":0..100, "progress":0..1}   — human output always goes to stderr.
exec 3>&1
_jesc() {
  local s="${1//\\/\\\\}"; s="${s//\"/\\\"}"
  s="${s//$'\n'/ }"; s="${s//$'\r'/ }"; s="${s//$'\t'/ }"
  printf '%s' "$s"
}
jlog() {
  [[ "${JSON_OUTPUT:-0}" == "1" ]] || return 0
  local phase="$1" step="$2" status="$3" msg="$4" pct="${5:-0}" type="progress"
  case "$status" in error|fail) type="error" ;; warn) type="log" ;; esac
  printf '{"type":"%s","ts":"%s","phase":"%s","step":"%s","status":"%s","msg":"%s","pct":%s,"progress":%s}\n' \
    "$type" "$(date -u +%FT%TZ)" "$(_jesc "$phase")" "$(_jesc "$step")" "$(_jesc "$status")" \
    "$(_jesc "$msg")" "$pct" "$(awk -v p="$pct" 'BEGIN{printf "%.2f", p/100}')" >&3
}
jdone() {  # final event: version, path, profile
  [[ "${JSON_OUTPUT:-0}" == "1" ]] || return 0
  printf '{"type":"done","version":"%s","path":"%s","profile":"%s","progress":1}\n' \
    "$(_jesc "$1")" "$(_jesc "$2")" "$(_jesc "$3")" >&3
}
dry() { [[ "$DRY_RUN" == "1" ]] && { warn "[dry-run] $*"; return 0; } || return 1; }

warn()  { echo -e "${Y}[!]${NC} $*" >&2; jlog "warn" "" "warn" "$*"; }
fail()  { echo -e "${R}[✗]${NC} $*" >&2; jlog "error" "" "fail" "$*"; exit 1; }
ask()   { echo -e "${C}[?]${NC} $*" >&2; }
step()  { echo -e "\n${BOLD}${B}── $* ${NC}${D}──────────────────────────────────────${NC}" >&2; }

# ── Global State ─────────────────────────────────────────────
OS=""           # linux | macos | windows
ARCH=""         # x86_64 | arm64
INSTALL_MODE="" # native | uv | docker | source
SOURCE_FROM=""  # git | registry
SOURCE_BRANCH="master"
INSTALL_PATH=""
ENVIRONMENT="development"
INSTANCE_ID="tbv2_main"
FEATURES="core cli"
OPT_NGINX=false
OPT_DOCKER=false
OPT_OLLAMA=false
OPT_REGISTRY=false
REGISTRY_URL="${REGISTRY_API%/api/v1}"
RUNTIME=""      # uv | venv | none
UV_BIN=""
PYTHON_BIN=""
REGISTRY_REACHABLE=false
ACTION="install" # install | update | uninstall
FOUND_INSTALL=""  # first existing installation seen by phase_discovery

# ── Args ─────────────────────────────────────────────────────
CONFIG_FILE=""
JSON_OUTPUT=0
DRY_RUN=0
ASSUME_YES=""
TB_VERSION_TARGET=""
TB_LANGUAGE=""   # de | en -> manifest app.language (Tauri wizard)
TB_PROFILE=""    # local | server | developer -> `tb -init <profile>` after install
UI_AFTER=""      # cli | browser | none (default: cli on a TTY, else none)
AUTOSTART=""     # yes | no | "" (ask, preselected): `tb tray autostart on` after install
while [ $# -gt 0 ]; do
  arg="$1"; shift
  case $arg in
    --uninstall)           ACTION="uninstall" ;;
    --update)              ACTION="update" ;;
    --config=*)            CONFIG_FILE="${arg#*=}" ;;
    --config)              CONFIG_FILE="${1:-}"; shift || true ;;
    --yes)                 ASSUME_YES="yes" ;;
    --no)                  ASSUME_YES="no" ;;
    --mode=*)              INSTALL_MODE="${arg#*=}" ;;
    --mode)                INSTALL_MODE="${1:-}"; shift || true ;;
    --path=*)              INSTALL_PATH="${arg#*=}" ;;
    --path)                INSTALL_PATH="${1:-}"; shift || true ;;
    --profile=*)           TB_PROFILE="${arg#*=}" ;;
    --ui=*)                UI_AFTER="${arg#*=}" ;;
    --autostart=*)         AUTOSTART="${arg#*=}" ;;
    --json-output)         JSON_OUTPUT=1 ;;
    --dry-run)             DRY_RUN=1 ;;
    --source=*)            SOURCE_FROM="${arg#*=}" ;;
    --version=*)           TB_VERSION_TARGET="${arg#*=}" ;;
    --help|-h)
      echo "Usage: bash installer.sh [options]"
      echo "  --config <file>     Load install config from YAML"
      echo "  --mode <mode>       native | uv | docker | source"
      echo "  --path <dir>        Custom install directory"
      echo "  --source <src>      github | registry (default: registry, fallback github)"
      echo "  --version <ver>     nightly | latest | x.x.x (default: latest)"
      echo "  --profile=<p>       local | server | developer (skips the onboarding questions)"
      echo "  --ui=<ui>           after install: cli | browser | none"
      echo "  --autostart=<a>     yes | no: start the ToolBox and its tray icon after login (desktops only)"
      echo "  --json-output       Machine-readable JSON-Lines output for GUI integration"
      echo "  --dry-run           Validate config and phases without installing"
      echo "  --update            Update existing installation"
      echo "  --uninstall         Remove ToolBoxV2"
      exit 0 ;;
  esac
done

# ============================================================
# HELPERS
# ============================================================

os_default_path() {
  case "$OS" in
    linux)  echo "/opt/toolboxv2" ;;
    macos)  echo "${HOME}/Library/Application Support/toolboxv2" ;;
    *)      echo "${HOME}/.toolboxv2" ;;
  esac
}

appdata_path() {
  case "$OS" in
    linux)  echo "${HOME}/.local/share/toolboxv2" ;;
    macos)  echo "${HOME}/Library/Application Support/toolboxv2" ;;
    *)      echo "${HOME}/.toolboxv2" ;;
  esac
}

bin_dir() {
  case "$OS" in
    linux|macos) echo "/usr/local/bin" ;;
    *)           echo "${HOME}/.local/bin" ;;
  esac
}

# Simple YAML field reader (no yq dependency)
yaml_get() {
  local file="$1" key="$2" default="${3:-}"
  local val
  val=$(grep -E "^${key}:" "$file" 2>/dev/null | head -1 | sed 's/^[^:]*: *//' | tr -d '"' || true)
  echo "${val:-$default}"
}

confirm() {
  local msg="$1" default="${2:-y}"
  local prompt
  [ "$default" = "y" ] && prompt="[Y/n]" || prompt="[y/N]"
  ask "${msg} ${prompt}: "
  if ! read -r reply; then reply=""; fi
  reply="${reply:-$default}"
  [[ "$reply" =~ ^[Yy] ]]
}

# Same rule as `why_not` in tb_core/tray: over SSH and without a display there is no icon.
has_desktop() {
  [ -z "${SSH_CONNECTION:-}${SSH_TTY:-}" ] || return 1
  [ "$(uname -s)" = "Darwin" ] || [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]
}

prompt_with_default() {
  local msg="$1" default="$2"
  ask "${msg} (default: ${C}${default}${NC}): "
  if ! read -r reply; then reply=""; fi
  echo "${reply:-$default}"
}

check_disk_space() {
  local path="$1"
  local parent="$path"
  while [ ! -d "$parent" ]; do parent="$(dirname "$parent")"; done
  local avail
  avail=$(df -m "$parent" 2>/dev/null | awk 'NR==2{print $4}' || echo 9999)
  [ "$avail" -ge "$MIN_DISK_MB" ] || fail "Not enough disk space (need ${MIN_DISK_MB}MB, have ${avail}MB at ${parent})"
}

download() {
  local url="$1" dest="$2"
  if command -v curl &>/dev/null; then
    curl -fsSL --progress-bar "$url" -o "$dest"
  elif command -v wget &>/dev/null; then
    wget -q --show-progress "$url" -O "$dest"
  else
    fail "Neither curl nor wget found"
  fi
}

registry_get() {
  local path="$1"
  if command -v curl &>/dev/null; then
    curl -fsSL "${REGISTRY_API}${path}" 2>/dev/null || true
  else
    wget -qO- "${REGISTRY_API}${path}" 2>/dev/null || true
  fi
}

# ============================================================
# PHASE 0 — DISCOVERY
# ============================================================
phase_discovery() {
  step "Phase 0 — Discovery"

  # OS + Arch
  case "$(uname -s)" in
    Linux*)  OS="linux" ;;
    Darwin*) OS="macos" ;;
    MINGW*|CYGWIN*|MSYS*) OS="windows" ;;
    *)       fail "Unsupported OS: $(uname -s)" ;;
  esac
  case "$(uname -m)" in
    x86_64|amd64) ARCH="x86_64" ;;
    arm64|aarch64) ARCH="arm64" ;;
    *) fail "Unsupported architecture: $(uname -m)" ;;
  esac
  info "Platform: ${OS}/${ARCH}"

  # Scan for existing installations
  local found_installs=()
  local scan_paths=(
    "/opt/toolboxv2"
    "${HOME}/.local/share/toolboxv2"
    "${HOME}/.toolboxv2"
    "${HOME}/Library/Application Support/toolboxv2"
    "${TB_HOME:-__unset__}"
    "${TOOLBOX_HOME:-__unset__}"   # legacy (< 0.1.29): only to find old installs
  )

  for p in "${scan_paths[@]}"; do
    [ "$p" = "__unset__" ] && continue
    if [ -f "${p}/install.manifest" ]; then
      found_installs+=("$p")
    fi
  done

  # Check PATH for existing tb binary
  if command -v tb &>/dev/null; then
    local tb_path
    tb_path=$(command -v tb)
    info "Existing 'tb' binary found: ${tb_path}"
    found_installs+=("$(dirname "$(dirname "$tb_path")")")
  fi

  # Check Docker for TB images
  if command -v docker &>/dev/null; then
    local docker_images
    docker_images=$(docker images --format "{{.Repository}}:{{.Tag}}" 2>/dev/null | grep -i toolboxv2 || true)
    [ -n "$docker_images" ] && info "Docker TB image(s) found: ${docker_images}"
  fi

  if [ ${#found_installs[@]} -gt 0 ]; then
    FOUND_INSTALL="${found_installs[0]}"
    echo ""
    warn "Existing ToolBoxV2 installation(s) found:"
    for p in "${found_installs[@]}"; do
      local ver
      ver=$(yaml_get "${p}/install.manifest" "tb_version" "unknown")
      local mode
      mode=$(yaml_get "${p}/install.manifest" "install_mode" "unknown")
      echo "  ${C}${p}${NC}  (${mode}, v${ver})"
    done
    echo ""
    if [ "$ACTION" = "install" ]; then
      if [ "$ASSUME_YES" = "yes" ]; then
        ACTION="update"
        INSTALL_PATH="${found_installs[0]}"
        info "assume=yes -> updating existing installation at ${INSTALL_PATH}"
      else
        if confirm "Update existing installation?"; then
          ACTION="update"
          INSTALL_PATH="${found_installs[0]}"
        else
          confirm "Install fresh alongside?" || fail "Aborted."
        fi
      fi
    fi
  else
    info "No existing installation found — fresh install"
  fi
}

# ============================================================
# PHASE 1 — CONFIG
# ============================================================
phase_config() {
  step "Phase 1 — Configuration"

  # Load config file if given or found
  if [ -z "$CONFIG_FILE" ] && [ -f "tb-install.yaml" ]; then
    CONFIG_FILE="tb-install.yaml"
    info "Found tb-install.yaml in current directory"
  fi

  if [ -n "$CONFIG_FILE" ]; then
    [ -f "$CONFIG_FILE" ] || fail "Config file not found: ${CONFIG_FILE}"
    info "Loading config: ${CONFIG_FILE}"
    [ -z "$INSTALL_MODE" ]  && INSTALL_MODE=$(yaml_get "$CONFIG_FILE" "install_mode" "")
    [ -z "$INSTALL_PATH" ]  && INSTALL_PATH=$(yaml_get "$CONFIG_FILE" "install_path" "")
    SOURCE_FROM=$(yaml_get "$CONFIG_FILE" "source_from" "git")
    SOURCE_BRANCH=$(yaml_get "$CONFIG_FILE" "source_branch" "master")
    ENVIRONMENT=$(yaml_get "$CONFIG_FILE" "environment" "development")
    INSTANCE_ID=$(yaml_get "$CONFIG_FILE" "instance_id" "tbv2_main")
    OPT_NGINX=$(yaml_get "$CONFIG_FILE" "optional.nginx" "false")
    OPT_DOCKER=$(yaml_get "$CONFIG_FILE" "optional.docker_runtime" "false")
    OPT_OLLAMA=$(yaml_get "$CONFIG_FILE" "optional.ollama" "false")
    OPT_REGISTRY=$(yaml_get "$CONFIG_FILE" "optional.registry" "false")
    [ -n "$ASSUME_YES" ]      || ASSUME_YES=$(yaml_get "$CONFIG_FILE" "assume" "")     # yes|no|""(ask)
    [ "$ACTION" = "install" ] && ACTION=$(yaml_get "$CONFIG_FILE" "action" "$ACTION")
    [ -n "$TB_PROFILE" ]      || TB_PROFILE=$(yaml_get "$CONFIG_FILE" "profile" "")
    TB_LANGUAGE=$(yaml_get "$CONFIG_FILE" "language" "")
    [ -n "$UI_AFTER" ]        || UI_AFTER=$(yaml_get "$CONFIG_FILE" "ui" "")
    [ -n "$AUTOSTART" ]       || AUTOSTART=$(yaml_get "$CONFIG_FILE" "autostart" "")
    [ -z "$ENVIRONMENT" ]     || true   # env weiter unten via yaml_get gefuellt (L304), hier nur assume/action

    # Features from config (space-separated line under features:)
    local feat_line
    feat_line=$(grep -A1 "^features:" "$CONFIG_FILE" 2>/dev/null | tail -1 | tr -d ' []' | tr ',' ' ' || true)
    [ -n "$feat_line" ] && FEATURES="$feat_line"
    # T5/F1: einfacher Config-Schluessel tb_features (kommagetrennt) ueberschreibt FEATURES
    tb_features_cfg=""
    tb_features_cfg=$(yaml_get "$CONFIG_FILE" "tb_features" "")
    [ -n "$tb_features_cfg" ] && FEATURES=$(echo "$tb_features_cfg" | tr ',' ' ')
  fi

  # Interactive fallback for each missing value
  # Install mode
  if [ -z "$INSTALL_MODE" ]; then
    echo ""
    echo -e "  Select install mode:"
    echo -e "  ${C}1)${NC} native   — Single binary, no Python required ${D}(recommended)${NC}"
    echo -e "  ${C}2)${NC} uv       — Python package via uv tool"
    echo -e "  ${C}3)${NC} docker   — Containerized, isolated"
    echo -e "  ${C}4)${NC} source   — Full source from Git or Registry"
    ask "Mode [1-4] (default: 1): "
    read -r mode_choice || mode_choice=""   # EOF/piped-sicher (set -e!) — S5/R17-Befund
    case "${mode_choice:-1}" in
      1) INSTALL_MODE="native" ;;
      2) INSTALL_MODE="uv" ;;
      3) INSTALL_MODE="docker" ;;
      4) INSTALL_MODE="source" ;;
      *) INSTALL_MODE="native" ;;
    esac
  fi

  # source_from sub-selection
  if [ "$INSTALL_MODE" = "source" ] && [ -z "$SOURCE_FROM" ]; then
    echo -e "  Source from:"
    echo -e "  ${C}1)${NC} git      — Clone from GitHub (editable dev tree)"
    echo -e "  ${C}2)${NC} registry — Download release tarball"
    ask "Source [1-2] (default: 1): "
    read -r src_choice || src_choice=""    # EOF/piped-sicher
    [ "${src_choice:-1}" = "2" ] && SOURCE_FROM="registry" || SOURCE_FROM="git"
  fi
  SOURCE_FROM="${SOURCE_FROM:-git}"

  # Features
  echo ""
  echo "  Included (always): ${G}mini core${NC}"
  echo "  Optional modules:"
  local sel_features="$FEATURES"
  if [ -n "$ASSUME_YES" ] && [ -z "${tb_features_cfg:-}" ]; then
    # R3: non-interactive ohne tb_features in Config -> bekannte Module aktivieren
    for feat in $MODULES_OPTIONAL; do
      echo "$sel_features" | grep -qw "$feat" || sel_features="$sel_features $feat"
    done
  fi
  for feat in $MODULES_OPTIONAL; do
    if [ -n "$ASSUME_YES" ]; then break; fi
    local already=false
    echo "$sel_features" | grep -qw "$feat" && already=true
    local currently
    $already && currently="${G}yes${NC}" || currently="${D}no${NC}"
    if confirm "  Enable ${BOLD}${feat}${NC}? [currently: ${currently}]" "$($already && echo y || echo n)"; then
      echo "$sel_features" | grep -qw "$feat" || sel_features="$sel_features $feat"
    else
      sel_features=$(echo "$sel_features" | tr ' ' '\n' | grep -v "^${feat}$" | tr '\n' ' ')
    fi
  done
  FEATURES=$(echo "$sel_features" | xargs)  # trim whitespace

  # Tray icon (tb_core/tray): only where there is a desktop
  if has_desktop && [ "$TB_PROFILE" != "server" ] && [ "$INSTALL_MODE" != "docker" ]; then
    if ! echo "$FEATURES" | grep -qwE "desktop|tray"; then
      # an exact list in the config stays as it is, unless the config asks for the start after login
      if [ -n "${tb_features_cfg:-}" ] && [ "$AUTOSTART" != "yes" ]; then AUTOSTART="no"; else FEATURES="$FEATURES tray"; fi
    fi
    if [ -z "$AUTOSTART" ]; then
      if [ -n "$ASSUME_YES" ]; then AUTOSTART="$ASSUME_YES"
      elif confirm "Start the ToolBox and its tray icon after login?" "y"; then AUTOSTART="yes"
      else AUTOSTART="no"; fi
    fi
    log "Start after login: ${AUTOSTART}"
  else
    AUTOSTART="no"
  fi

  # Environment
  if [ -n "$ASSUME_YES" ]; then
    ENVIRONMENT="${ENVIRONMENT:-production}"
  elif [ -z "$ENVIRONMENT" ] || [ "$ENVIRONMENT" = "development" ]; then
    ENVIRONMENT=$(prompt_with_default "Environment" "development")
  fi

  # Install path
  local default_path
  default_path=$(os_default_path)
  if [ -z "$INSTALL_PATH" ] && [ -z "$ASSUME_YES" ]; then
    ask "Custom install path? Leave empty for default (${C}${default_path}${NC}): "
    read -r custom_path || custom_path=""  # EOF/piped-sicher
    INSTALL_PATH="${custom_path:-$default_path}"
  fi
  INSTALL_PATH="${INSTALL_PATH:-$default_path}"

  log "Mode: ${INSTALL_MODE}${INSTALL_MODE:+ }${SOURCE_FROM:+(${SOURCE_FROM})}"
  log "Path: ${INSTALL_PATH}"
  log "Env:  ${ENVIRONMENT}"
  log "Modules: ${FEATURES_IMMUTABLE} ${FEATURES}"
}

# ============================================================
# PHASE 2 — PRE-FLIGHT
# ============================================================
phase_preflight() {
  step "Phase 2 — Pre-flight Checks"

  # 1. Custom path validation
  info "Checking install path: ${INSTALL_PATH}"
  if [ -e "$INSTALL_PATH" ] && [ ! -d "$INSTALL_PATH" ]; then
    fail "${INSTALL_PATH} exists and is not a directory"
  fi
  check_disk_space "$INSTALL_PATH"
  # Write test
  mkdir -p "$INSTALL_PATH" 2>/dev/null || {
    warn "Cannot create ${INSTALL_PATH} — try with sudo or choose a different path"
    INSTALL_PATH=$(prompt_with_default "Enter writable install path" "$(appdata_path)")
    mkdir -p "$INSTALL_PATH" || fail "Cannot create ${INSTALL_PATH}"
  }
  local testfile="${INSTALL_PATH}/.tb_write_test"
  touch "$testfile" 2>/dev/null || {
    INSTALL_PATH=$(prompt_with_default "Path not writable. Enter writable path" "$(appdata_path)")
    mkdir -p "$INSTALL_PATH" && touch "${INSTALL_PATH}/.tb_write_test" || fail "Cannot write to ${INSTALL_PATH}"
    testfile="${INSTALL_PATH}/.tb_write_test"
  }
  rm -f "$testfile"
  log "Install path OK: ${INSTALL_PATH}"

  # 2. DNS / network
  info "Checking network..."
  if command -v curl &>/dev/null; then
    curl -fsS --max-time 3 "https://1.1.1.1" -o /dev/null 2>/dev/null || \
    curl -fsS --max-time 3 "https://github.com" -o /dev/null 2>/dev/null || \
      fail "No network connectivity. Installer requires internet access."
  else
    wget -q --timeout=3 -O /dev/null "https://1.1.1.1" 2>/dev/null || \
      fail "No network connectivity."
  fi
  log "Network OK"

  # 3. Registry reachable?
  info "Checking registry..."
  local health
  health=$(registry_get "/health" || true)
  if echo "$health" | grep -q '"healthy"'; then
    REGISTRY_REACHABLE=true
    log "Registry OK (${REGISTRY_API})"
  else
    warn "Registry unreachable — using GitHub Releases as fallback"
    REGISTRY_REACHABLE=false
  fi

  # 4. Runtime detection (native/docker skip this)
  if [ "$INSTALL_MODE" = "native" ] || [ "$INSTALL_MODE" = "docker" ]; then
    RUNTIME="none"
    log "Runtime: none required for ${INSTALL_MODE} mode"
  else
    # 0. uv bundled with the Tauri app (sidecar) wins: no download, no PATH luck
    if [ -n "${TB_UV_BIN:-}" ] && [ -x "${TB_UV_BIN}" ]; then
      # Copy into the install dir: tb wrappers/updates must not depend on the app bundle.
      UV_BIN="$TB_UV_BIN"
      if ! dry "copy bundled uv"; then
        mkdir -p "${INSTALL_PATH}/bin" && cp -f "$TB_UV_BIN" "${INSTALL_PATH}/bin/uv" \
          && chmod +x "${INSTALL_PATH}/bin/uv" && UV_BIN="${INSTALL_PATH}/bin/uv"
      fi
      RUNTIME="uv"
      log "Runtime: bundled uv at ${UV_BIN}"
    # Try uv first
    elif command -v uv &>/dev/null; then
      UV_BIN=$(command -v uv)
      RUNTIME="uv"
      log "Runtime: uv found at ${UV_BIN}"
    else
      # Try Python 3.11+
      for py in python3.13 python3.12 python3.11 python3 python; do
        if command -v "$py" &>/dev/null; then
          local pyver
          pyver=$("$py" -c "import sys; print(sys.version_info >= (3,11))" 2>/dev/null || echo "False")
          if [ "$pyver" = "True" ]; then
            PYTHON_BIN=$(command -v "$py")
            RUNTIME="venv"
            log "Runtime: Python found at ${PYTHON_BIN} (venv fallback)"
            break
          fi
        fi
      done

      # Bootstrap uv if still no runtime
      if [ -z "$RUNTIME" ] && dry "bootstrap uv"; then
        RUNTIME="uv"; UV_BIN="uv"
      elif [ -z "$RUNTIME" ]; then
        info "No runtime found — bootstrapping uv..."
        if command -v curl &>/dev/null; then
          curl -LsSf https://astral.sh/uv/install.sh | sh
        else
          wget -qO- https://astral.sh/uv/install.sh | sh
        fi
        export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:$PATH"
        command -v uv &>/dev/null || fail "uv bootstrap failed — install manually: https://docs.astral.sh/uv/"
        UV_BIN=$(command -v uv)
        RUNTIME="uv"
        log "Runtime: uv bootstrapped at ${UV_BIN}"
      fi
    fi
  fi

  # 5. Optional tools (config → fragen wenn nicht gesetzt)
  _check_optional "docker"  "$OPT_DOCKER"  "Docker runtime"  "docker --version"
  _check_optional "nginx"   "$OPT_NGINX"   "nginx"           "nginx -v"
  _check_optional "ollama"  "$OPT_OLLAMA"  "Ollama (LLM)"    "ollama --version"
}

_check_optional() {
  local name="$1" cfg_val="$2" label="$3" test_cmd="$4"
  local present=false
  command -v "$name" &>/dev/null && present=true

  case "$cfg_val" in
    true)
      $present && { log "${label} already installed"; return; }
      info "Installing ${label} (required by config)..."
      _install_optional "$name"
      ;;
    false)
      $present && info "${label} present (skipped by config)" || true
      ;;
    "")
      if ! $present; then
        if confirm "${label} not found. Install it?"; then
          _install_optional "$name"
        fi
      else
        log "${label} found"
      fi
      ;;
  esac
}

_install_optional() {
  local name="$1"
  dry "install optional ${name}" && return 0
  case "$name" in
    docker)
      case "$OS" in
        linux)  curl -fsSL https://get.docker.com | sh ;;
        macos)  warn "Install Docker Desktop from https://docker.com/products/docker-desktop" ;;
      esac ;;
    nginx)
      case "$OS" in
        linux)
          if command -v apt-get &>/dev/null; then sudo apt-get install -y nginx
          elif command -v dnf &>/dev/null; then sudo dnf install -y nginx; fi ;;
        macos) brew install nginx ;;
      esac ;;
    ollama)
      curl -fsSL https://ollama.ai/install.sh | sh ;;
    *)
      warn "Don't know how to install ${name} — please install manually" ;;
  esac
}

# ============================================================
# PHASE 3 — INSTALL
# ============================================================
phase_install() {
  step "Phase 3 — Install (${INSTALL_MODE})"

  mkdir -p "${INSTALL_PATH}/bin" "${INSTALL_PATH}/.data" \
           "${INSTALL_PATH}/.config" "${INSTALL_PATH}/logs"

  case "$INSTALL_MODE" in
    native)   _install_native ;;
    uv)       _install_uv ;;
    docker)   _install_docker ;;
    source)   _install_source ;;
  esac
}

_get_version_and_url() {
  # Returns: "VERSION URL CHECKSUM" — respects --source and --version flags
  local platform="$OS"
  local arch_tag
  [ "$ARCH" = "x86_64" ] && arch_tag="x64" || arch_tag="arm64"
  local fname="toolbox-${platform}-${arch_tag}"
  [ "$OS" = "windows" ] && fname="${fname}.exe"

  # Source priority: --source flag > registry (if reachable) > github
  local use_github=false
  [ "$SOURCE_FROM" = "github" ] && use_github=true
  [ -z "$SOURCE_FROM" ] && ! $REGISTRY_REACHABLE && use_github=true

  # Registry path
  if ! $use_github && $REGISTRY_REACHABLE; then
    local resp
    local ver_path="/artifacts/${TB_ARTIFACT_NAME}/latest"
    [ "$TB_VERSION_TARGET" != "latest" ] && [ -n "$TB_VERSION_TARGET" ] && ver_path="/artifacts/${TB_ARTIFACT_NAME}/${TB_VERSION_TARGET}"
    resp=$(registry_get "${ver_path}?platform=${platform}&architecture=${ARCH}" || true)
    if [ -n "$resp" ]; then
      local version url checksum
      version=$(echo "$resp" | grep -oE '"version"[: ]*"[^"]*"' | head -1 | cut -d'"' -f4)
      checksum=$(echo "$resp" | grep -oE '"checksum"[: ]*"[^"]*"' | head -1 | cut -d'"' -f4)
      url=$(echo "$resp" | grep -oE '"url"[: ]*"[^"]*"' | head -1 | cut -d'"' -f4)
      [ -n "$url" ] && { echo "$version $url $checksum"; return; }
    fi
    warn "Registry lookup failed — falling back to GitHub"
  fi

  # GitHub path: nightly tag or latest release
  local tag=""
  if [ "$TB_VERSION_TARGET" = "nightly" ]; then
    download "https://api.github.com/repos/${GITHUB_REPO}/releases/tags/nightly" /tmp/tb_release.json 2>/dev/null
    tag=$(grep -oE '"tag_name"[: ]*"[^"]*"' /tmp/tb_release.json 2>/dev/null | head -1 | cut -d'"' -f4)
  elif [ -z "$TB_VERSION_TARGET" ] || [ "$TB_VERSION_TARGET" = "latest" ]; then
    download "https://api.github.com/repos/${GITHUB_REPO}/releases/latest" /tmp/tb_release.json 2>/dev/null
    tag=$(grep -oE '"tag_name"[: ]*"[^"]*"' /tmp/tb_release.json 2>/dev/null | head -1 | cut -d'"' -f4)
  else
    tag="$TB_VERSION_TARGET"
  fi
  if [ -z "$tag" ]; then
    jlog install resolve error "Could not determine release tag (version=${TB_VERSION_TARGET:-latest})" 10
    return 1
  fi

  local url="https://github.com/${GITHUB_REPO}/releases/download/${tag}/${fname}"
  jlog install resolve done "Resolved: v${tag}" 20
  echo "${tag#v} $url "
}

_install_native() {
  info "Fetching latest binary..."
  read -r tb_version dl_url checksum <<< "$(_get_version_and_url)"
  [ -z "$dl_url" ] && fail "Could not determine download URL"
  info "Downloading ToolBoxV2 v${tb_version}..."

  local bin_dest="${INSTALL_PATH}/bin/tb"
  download "$dl_url" "$bin_dest"
  chmod +x "$bin_dest"

  # Verify checksum if available
  if [ -n "$checksum" ] && command -v sha256sum &>/dev/null; then
    local actual
    actual=$(sha256sum "$bin_dest" | awk '{print $1}')
    [ "$actual" = "$checksum" ] || fail "Checksum mismatch — download may be corrupted"
    log "Checksum verified"
  fi

  # GLIBC compatibility guard — execute once; catches bundled libs too (onefile)
  local probe
  probe=$("$bin_dest" --version 2>&1 | head -5 || true)
  if echo "$probe" | grep -q 'GLIBC_2\.'; then
    local need_glibc
    need_glibc=$(echo "$probe" | grep -oE 'GLIBC_2\.[0-9]+' | sort -Vu | tail -1)
    warn "Binary requires ${need_glibc} — this system's libc is older"
    if command -v uv &>/dev/null; then
      warn "Falling back to uv mode (Python-based, no GLIBC requirement)"
      rm -f "$bin_dest"
      INSTALL_MODE="uv"
      RUNTIME="uv"
      UV_BIN=$(command -v uv)
      _install_uv
      return
    fi
    fail "System libc too old. Run with --mode uv or update your OS."
  fi

  # Symlink to system bin
  local sys_bin
  sys_bin=$(bin_dir)
  mkdir -p "$sys_bin"
  ln -sf "$bin_dest" "${sys_bin}/tb" 2>/dev/null || \
    warn "Could not symlink to ${sys_bin}/tb — add ${INSTALL_PATH}/bin to PATH manually"

  log "Binary installed: ${bin_dest}"
  echo "$tb_version"
}

# T5/F2: Paket-Spezifikation; mit TB_WHEEL (existierende .whl) als PEP-508-Direct-Reference
pkg_spec() {
  local extras
  extras=$(echo "$FEATURES" | tr ' ' '\n' | grep -v -E '^(core|mini)$' | sed '/^$/d' | paste -sd',' -)
  if [ -n "${TB_WHEEL:-}" ] && [ -f "$TB_WHEEL" ]; then
    if [ -n "$extras" ]; then
      echo "ToolBoxV2[${extras}] @ file://${TB_WHEEL}"
    else
      echo "ToolBoxV2 @ file://${TB_WHEEL}"
    fi
  else
    if [ -n "$extras" ]; then
      echo "ToolBoxV2[${extras}]"
    else
      echo "ToolBoxV2"
    fi
  fi
}

_install_uv() {
  info "Installing via uv tool..."
  local pkg
  pkg=$(pkg_spec)

  export UV_TOOL_DIR="${INSTALL_PATH}/uv-tools"
  export UV_TOOL_BIN_DIR="${INSTALL_PATH}/bin"
  mkdir -p "$UV_TOOL_DIR" "$UV_TOOL_BIN_DIR"
  if ! "$UV_BIN" tool install "$pkg" --force; then
    fail "uv tool install failed (pkg=${pkg})"
  fi
  log "Installed: ${pkg} via uv"

  # _install_uv extras already sanitized above

  # Ensure uv tool bin is in PATH (`tool dir --bin`; plain `tool dir` is the venv root)
  local uv_bin_dir
  uv_bin_dir=$("$UV_BIN" tool dir --bin 2>/dev/null || echo "${UV_TOOL_BIN_DIR:-${HOME}/.local/bin}")
  export PATH="${uv_bin_dir}:$PATH"

  # Version straight from uv (tb --version prints to stderr / needs a booted app)
  local tb_ver
  tb_ver=$("$UV_BIN" tool list 2>/dev/null | awk 'tolower($1)=="toolboxv2"{sub(/^v/,"",$2);print $2;exit}')
  echo "${tb_ver:-unknown}"
}

_install_venv() {
  # pip/venv fallback path
  info "Installing via pip/venv..."
  local venv_path="${INSTALL_PATH}/.venv"
  "$PYTHON_BIN" -m venv "$venv_path"
  local pip="${venv_path}/bin/pip"
  "$pip" install --upgrade pip -q

  local pkg
  pkg=$(pkg_spec)

  "$pip" install "$pkg" -q
  log "Installed: ${pkg} in ${venv_path}"

  # Write wrapper script
  cat > "${INSTALL_PATH}/bin/tb" << EOF
#!/usr/bin/env bash
exec "${venv_path}/bin/tb" "\$@"
EOF
  chmod +x "${INSTALL_PATH}/bin/tb"

  local tb_ver
  tb_ver=$("${venv_path}/bin/tb" --version 2>/dev/null | grep -o '[0-9][0-9.]*' | head -1 || echo "unknown")
  echo "$tb_ver"
}

_install_docker() {
  command -v docker &>/dev/null || fail "Docker not found — run pre-flight or install Docker first"
  local image="ghcr.io/markinhaus/toolboxv2:latest"
  info "Pulling Docker image: ${image}"
  docker pull "$image"

  # Write tb wrapper script
  cat > "${INSTALL_PATH}/bin/tb" << EOF
#!/usr/bin/env bash
exec docker run --rm -it \\
  -v "${INSTALL_PATH}/.data:/data" \\
  -e TB_HOME=/data \\
  --name toolboxv2 \\
  ${image} "\$@"
EOF
  chmod +x "${INSTALL_PATH}/bin/tb"

  local sys_bin
  sys_bin=$(bin_dir)
  ln -sf "${INSTALL_PATH}/bin/tb" "${sys_bin}/tb" 2>/dev/null || true
  log "Docker wrapper installed"
  echo "latest"
}

_install_source() {
  info "Installing from source (${SOURCE_FROM})..."
  local src_dir="${INSTALL_PATH}/src"
  local tb_ver="unknown"

  if [ "$SOURCE_FROM" = "git" ]; then
    command -v git &>/dev/null || fail "git not found — install git first"
    if [ -d "${src_dir}/.git" ]; then
      info "Existing repo found — pulling..."
      git -C "$src_dir" fetch origin
      git -C "$src_dir" checkout "$SOURCE_BRANCH"
      git -C "$src_dir" pull origin "$SOURCE_BRANCH"
    else
      git clone --branch "$SOURCE_BRANCH" --depth 1 \
        "https://github.com/${GITHUB_REPO}.git" "$src_dir"
    fi
  else
    # Registry tarball
    [ -z "$1" ] && tb_ver="latest" || tb_ver="$1"
    local resp dl_url
    resp=$(registry_get "/packages/ToolBoxV2/versions/${tb_ver}/download" || true)
    dl_url=$(echo "$resp" | grep -o '"url":"[^"]*"' | head -1 | cut -d'"' -f4)
    [ -z "$dl_url" ] && fail "Could not get tarball URL from registry"
    info "Downloading source tarball..."
    download "$dl_url" /tmp/tbv2_src.tar.gz
    mkdir -p "$src_dir"
    tar -xzf /tmp/tbv2_src.tar.gz -C "$src_dir" --strip-components=1
    rm /tmp/tbv2_src.tar.gz
  fi

  # Sync deps
  cd "$src_dir"
  if [ "$RUNTIME" = "uv" ]; then
    local extras
    extras=$(echo "$FEATURES" | tr ' ' '\n' | grep -v -E '^(core|mini)$' | sed '/^$/d' | paste -sd',' -)
    if [ -n "$extras" ]; then
      "$UV_BIN" sync --extra "$extras"
    else
      "$UV_BIN" sync
    fi
    # Write wrapper
    cat > "${INSTALL_PATH}/bin/tb" << EOF
#!/usr/bin/env bash
cd "${src_dir}" && exec "${UV_BIN}" run tb "\$@"
EOF
  else
    "$PYTHON_BIN" -m venv "${src_dir}/.venv"
    "${src_dir}/.venv/bin/pip" install -e ".[${FEATURES// /,}]" -q
    cat > "${INSTALL_PATH}/bin/tb" << EOF
#!/usr/bin/env bash
exec "${src_dir}/.venv/bin/tb" "\$@"
EOF
  fi
  chmod +x "${INSTALL_PATH}/bin/tb"
  ln -sf "${INSTALL_PATH}/bin/tb" "$(bin_dir)/tb" 2>/dev/null || true

  tb_ver=$(${INSTALL_PATH}/bin/tb --version 2>/dev/null | grep -o '[0-9][0-9.]*' | head -1 || echo "dev")
  cd - >/dev/null
  echo "$tb_ver"
}

# ============================================================
# PHASE 4 — MANIFEST & ENV
# ============================================================
phase_write_manifests() {
  local tb_version="$1"
  step "Phase 4 — Writing Manifests & Env"

  # Build id of the installed core (sha256 of the bundled wheel, handed in by
  # the Tauri app as TB_CORE_BUILD). Read BEFORE the manifest is rewritten.
  local core_build="${TB_CORE_BUILD:-$(yaml_get "${INSTALL_PATH}/install.manifest" "core_build" "")}"

  # install.manifest
  cat > "${INSTALL_PATH}/install.manifest" << EOF
installer_version: "${INSTALLER_VERSION}"
installed_at: "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
install_mode: "${INSTALL_MODE}"
source_from: "${SOURCE_FROM}"
source_branch: "${SOURCE_BRANCH}"
    # ^ master is the active branch
tb_version: "${tb_version}"
core_build: "${core_build}"
toolbox_home: "${INSTALL_PATH}"
bin_path: "${INSTALL_PATH}/bin/tb"
src_path: "${INSTALL_PATH}/src"
venv_path: "${INSTALL_PATH}/.venv"
runtime: "${RUNTIME}"
python_path: "${PYTHON_BIN}"
uv_path: "${UV_BIN}"
features: "${FEATURES_IMMUTABLE} ${FEATURES}"
optional_installed: "$(
  opts=""
  $OPT_NGINX && opts="$opts nginx"
  $OPT_DOCKER && opts="$opts docker"
  $OPT_OLLAMA && opts="$opts ollama"
  $OPT_REGISTRY && opts="$opts registry"
  echo $opts
)"
EOF
  log "Written: ${INSTALL_PATH}/install.manifest"

  # tb-manifest.yaml: created by 'tb -init <profile>' (T3), not by the installer.

  # .env (only missing vars)
  local env_file="${INSTALL_PATH}/.env"
  if [ ! -f "$env_file" ]; then
    # holds secrets later (JWT, TB_LOG_SALT): owner-only from the start (F31)
    ( umask 077; : > "$env_file" )
    cat > "$env_file" << EOF
# ToolBoxV2 Environment — generated by installer
# TB_HOME is never set here: the install dir is found via install.manifest.
TB_ENV="${ENVIRONMENT}"
TOOLBOXV2_BASE=localhost
TOOLBOXV2_BASE_PORT=8000
MINIO_ENDPOINT=
MINIO_ACCESS_KEY=
MINIO_SECRET_KEY=
EOF
    log "Written: ${env_file}"
  fi

  # Put bin/ on PATH via the shell profile. TB_HOME is NOT exported: the
  # install is found through install.manifest, and a global TB_HOME would
  # also redirect a source checkout (dev) away from its own folder.
  local profile_file
  case "$OS" in
    linux|macos)
      profile_file="${HOME}/.bashrc"
      [ -f "${HOME}/.zshrc" ] && profile_file="${HOME}/.zshrc"
      ;;
  esac
  if [ -n "${profile_file:-}" ]; then
    if ! grep -qF "${INSTALL_PATH}/bin" "$profile_file" 2>/dev/null; then
      echo "" >> "$profile_file"
      echo "# ToolBoxV2" >> "$profile_file"
      echo "export PATH=\"${INSTALL_PATH}/bin:\$PATH\"" >> "$profile_file"
      log "Added ${INSTALL_PATH}/bin to PATH in ${profile_file}"
    fi
  fi
}

# ============================================================
# UPDATE
# ============================================================
action_update() {
  step "Update"
  local manifest="${INSTALL_PATH}/install.manifest"
  [ -f "$manifest" ] || fail "No install.manifest found at ${INSTALL_PATH}"
  INSTALL_MODE=$(yaml_get "$manifest" "install_mode")
  RUNTIME=$(yaml_get "$manifest" "runtime")
  UV_BIN=$(yaml_get "$manifest" "uv_path")
  PYTHON_BIN=$(yaml_get "$manifest" "python_path")
  local icon=""                 # the running icon would go on with the old program
  if installed_tray status --json 2>/dev/null | grep -q '"icon": {"running": true'; then icon=1; installed_tray stop >&2 || true; fi

  case "$INSTALL_MODE" in
    native)
      local new_ver
      new_ver=$(_install_native)
      phase_write_manifests "$new_ver"
      ;;
    uv)
      if [ -n "${TB_WHEEL:-}" ] && [ -f "$TB_WHEEL" ]; then
        # Keep what the installation was made with: the one manifest writer
        # (phase_write_manifests) rewrites the file from these variables.
        SOURCE_FROM=$(yaml_get "$manifest" "source_from" "$SOURCE_FROM")
        SOURCE_BRANCH=$(yaml_get "$manifest" "source_branch" "$SOURCE_BRANCH")
        FEATURES=$(yaml_get "$manifest" "features" "core cli" | tr ' ' '\n' \
          | grep -v -E '^(core|mini)$' | sed '/^$/d' | paste -sd' ' -)
        local opt_installed
        opt_installed=" $(yaml_get "$manifest" "optional_installed" "") "
        case "$opt_installed" in *" nginx "*)    OPT_NGINX=true ;; esac
        case "$opt_installed" in *" docker "*)   OPT_DOCKER=true ;; esac
        case "$opt_installed" in *" ollama "*)   OPT_OLLAMA=true ;; esac
        case "$opt_installed" in *" registry "*) OPT_REGISTRY=true ;; esac
        local new_ver
        new_ver=$(_install_uv)
        phase_write_manifests "$new_ver"
        log "Updated via uv from wheel"
        jdone "$new_ver" "$INSTALL_PATH" ""
      else
        UV_TOOL_DIR="${INSTALL_PATH}/uv-tools" UV_TOOL_BIN_DIR="${INSTALL_PATH}/bin" "$UV_BIN" tool upgrade ToolBoxV2
        log "Updated via uv"
      fi
      ;;
    docker)
      docker pull ghcr.io/markinhaus/toolboxv2:latest
      log "Updated Docker image"
      ;;
    source)
      SOURCE_FROM=$(yaml_get "$manifest" "source_from" "git")
      SOURCE_BRANCH=$(yaml_get "$manifest" "source_branch" "master")
      FEATURES=$(yaml_get "$manifest" "features" "core cli")
      _install_source
      log "Updated from source"
      ;;
  esac
  if [ -n "$icon" ]; then installed_tray start >&2 || warn "The tray icon did not come back - run 'tb tray'"; fi
}

# ============================================================
# THE RUNNING TOOLBOX
# ============================================================
# `tb <args>` of this installation; only where the tray of tb_core/tray has run (older ones have no such commands).
installed_tray() {
  local home_path bin
  home_path=$(yaml_get "${INSTALL_PATH}/install.manifest" "toolbox_home" "$INSTALL_PATH")
  bin="${INSTALL_PATH}/bin/tb"
  [ -x "$bin" ] || bin="$(bin_dir)/tb"
  [ -f "${home_path}/.info/tray.lock" ] && [ -x "$bin" ] || return 1
  TB_HOME="$home_path" "$bin" tray "$@" </dev/null
}

# ============================================================
# UNINSTALL
# ============================================================
action_uninstall() {
  step "Uninstall"
  local manifest="${INSTALL_PATH}/install.manifest"
  [ -f "$manifest" ] || fail "No install.manifest found — cannot uninstall cleanly"

  local mode
  mode=$(yaml_get "$manifest" "install_mode")
  local home_path
  home_path=$(yaml_get "$manifest" "toolbox_home")

  warn "This will remove ToolBoxV2 from: ${home_path}"
  confirm "Continue with uninstall?" || fail "Aborted."

  installed_tray autostart off >&2 || true
  installed_tray quit --yes >&2 || true

  case "$mode" in
    docker)
      docker rm -f toolboxv2 2>/dev/null || true
      docker rmi ghcr.io/markinhaus/toolboxv2:latest 2>/dev/null || true
      ;;
    uv)
      # the folders as at the installation, else uv looks at the tools of the person
      UV_TOOL_DIR="${INSTALL_PATH}/uv-tools" UV_TOOL_BIN_DIR="${INSTALL_PATH}/bin" \
        "$(yaml_get "$manifest" "uv_path")" tool uninstall ToolBoxV2 >&2 || true
      ;;
  esac

  rm -f "$(bin_dir)/tb"
  confirm "Remove all data and config in ${home_path}? (${R}irreversible${NC})" "n" && rm -rf "$home_path"
  log "Uninstall complete"
}

# ============================================================
# SUMMARY
# ============================================================
print_summary() {
  local tb_version="$1"
  echo ""
  echo -e "${BOLD}${G}╔══════════════════════════════════════════════════╗${NC}"
  echo -e "${BOLD}${G}║   ToolBoxV2 v${tb_version} installed successfully   ║${NC}"
  echo -e "${BOLD}${G}╚══════════════════════════════════════════════════╝${NC}"
  echo ""
  echo -e "  ${BOLD}Home:${NC}     ${INSTALL_PATH}"
  echo -e "  ${BOLD}Mode:${NC}     ${INSTALL_MODE}"
  echo -e "  ${BOLD}Runtime:${NC}  ${RUNTIME}"
  echo -e "  ${BOLD}Modules:${NC} ${FEATURES_IMMUTABLE} ${FEATURES}"
  echo ""
  echo -e "  ${C}Next steps:${NC}"
  echo -e "  1. Reload shell:  ${BOLD}source ~/.bashrc${NC} (or open new terminal)"
  echo -e "  2. First run:     ${BOLD}tb${NC}"
  echo -e "  3. Check status:  ${BOLD}tb status${NC}"
  echo ""
}

# ============================================================
# Phase 6 — Onboarding hand-off (same flow as `tb` first run)
# ============================================================
phase_onboarding() {
  local tb_bin="$1"
  [ -x "$tb_bin" ] || tb_bin="$(command -v tb || true)"
  [ -n "$tb_bin" ] || { warn "tb not found — run 'tb' manually to finish setup"; return 0; }
  dry "onboarding" && return 0

  # Profile known (Tauri wizard / --profile): apply it non-interactively.
  if [ -n "$TB_PROFILE" ]; then
    jlog onboarding profile running "Applying profile ${TB_PROFILE}" 95
    # Success = tb's JSON result {"ok": true, ...}; older tb versions ignore
    # unknown -init values with exit 0, so the exit code alone is not proof.
    local init_out
    init_out=$("$tb_bin" -init "$TB_PROFILE" 2>&1 </dev/null || true)
    printf '%s\n' "$init_out" >&2
    if printf '%s' "$init_out" | grep -q '"ok": *true'; then
      jlog onboarding profile done "Profile ${TB_PROFILE} applied" 98
    else
      warn "Could not apply profile ${TB_PROFILE} (tb too old?) — run 'tb -init onboard'"
    fi
    if [ -n "$TB_LANGUAGE" ]; then
      "$tb_bin" manifest set app.language "$TB_LANGUAGE" >&2 </dev/null \
        || warn "Could not set the language — run 'tb manifest set app.language ${TB_LANGUAGE}'"
    fi
  fi

  if [ "$AUTOSTART" = "yes" ]; then
    "$tb_bin" tray autostart on >&2 </dev/null \
      || warn "Could not switch on the start after login — run 'tb tray autostart on'"
  fi

  local ui="${UI_AFTER:-}"
  if [ -z "$ui" ]; then
    if [ -t 0 ] && [ -t 2 ] && [[ "${JSON_OUTPUT:-0}" != "1" ]]; then ui="cli"; else ui="none"; fi
  fi
  case "$ui" in
    cli)
      # 3-question onboarding; tb itself skips it if already onboarded.
      [ -z "$TB_PROFILE" ] && [ -t 0 ] && "$tb_bin" -init onboard </dev/tty >&2 || true ;;
    browser)
      # Local web onboarding (127.0.0.1:8467), detached so the installer ends.
      jlog onboarding ui running "Opening onboarding in the browser" 99
      nohup "$tb_bin" -init web >/dev/null 2>&1 &
      info "Onboarding opens in your browser: http://127.0.0.1:8467" ;;
    none|*) : ;;
  esac
}

# ============================================================
# MAIN
# ============================================================
main() {
  # JSON mode: stdout carries only protocol lines (fd 3); human text -> stderr.
  [[ "${JSON_OUTPUT:-0}" == "1" ]] && exec 1>&2
  echo -e "${BOLD}${C}"
  echo "  ╔════════════════════════════════════════╗"
  echo "  ║     ToolBoxV2 Installer v${INSTALLER_VERSION}       ║"
  echo "  ╚════════════════════════════════════════╝"
  echo -e "${NC}"

  case "$ACTION" in
    install)
      jlog discovery start running "Detecting system" 2
      phase_discovery
      jlog config start running "Loading configuration" 4
      phase_config
      jlog preflight start running "Checking prerequisites" 6
      phase_preflight
      jlog install start running "Installing ToolBoxV2 (${INSTALL_MODE})" 8

      local tb_version="unknown"
      # Route to correct install function (--dry-run: validate only, touch nothing)
      local _dry_pkg=""
      case "$INSTALL_MODE" in uv|venv) _dry_pkg=" pkg=$(pkg_spec)";; esac
      if dry "install (${INSTALL_MODE}) -> ${INSTALL_PATH}${_dry_pkg}"; then
        tb_version="dry-run"
      elif [ "$INSTALL_MODE" = "uv" ] && [ "$RUNTIME" = "venv" ]; then
        tb_version=$(_install_venv)
      else
        tb_version=$(phase_install)
      fi

      jlog manifests write running "Writing manifests" 85
      dry "write manifests" || phase_write_manifests "$tb_version"

      # Phase 5: tb access — make tb globally available
      local tb_bin="${INSTALL_PATH}/bin/tb"
      if [ -f "$tb_bin" ] && ! dry "tb access"; then
        jlog install access running "Setting up tb global access" 90
        if "$tb_bin" access 2>/dev/null; then
          jlog install access done "tb accessible globally" 92
        else
          # Fallback: symlink already created in _install_native
          warn "tb access command failed — symlink fallback active"
          jlog install access done "tb accessible via symlink" 92
        fi
      fi

      print_summary "$tb_version"
      phase_onboarding "$tb_bin"
      jdone "$tb_version" "$INSTALL_PATH" "$TB_PROFILE"
      ;;
    update)
      jlog discovery start running "Detecting system" 2
      phase_discovery
      # --update without --path: the installation discovery found (one rule)
      [ -n "$INSTALL_PATH" ] || INSTALL_PATH="${FOUND_INSTALL:-}"
      [ -n "$INSTALL_PATH" ] || fail "No installation found to update (use --path)"
      jlog install start running "Updating ToolBoxV2" 8
      action_update
      ;;
    uninstall)
      phase_discovery
      action_uninstall
      ;;
  esac
}

main "$@"
