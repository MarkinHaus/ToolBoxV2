// Learn more about Tauri commands at https://tauri.app/develop/calling-rust/
// toolboxv2/simple-core/src-tauri/src/lib.rs
#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

mod hud_settings;
mod installer;
mod launch;
mod mode_manager;
mod worker_manager;

use std::sync::Mutex;
use tauri::{Emitter, Manager, State, WebviewUrl, WebviewWindowBuilder};
use worker_manager::WorkerManager;

// Re-export for use in other modules
use hud_settings::HudSettings;
use mode_manager::{switch_mode_animated, AppMode, ModeManager};

/// Application state containing all managers
struct AppState {
    worker_manager: Mutex<WorkerManager>,
    mode_manager: Mutex<ModeManager>,
    hud_settings: Mutex<HudSettings>,
}

#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! You've been greeted from Rust!", name)
}

/// Start the Python worker process
#[tauri::command]
async fn start_worker(state: State<'_, AppState>) -> Result<String, String> {
    let mut manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
    manager.start().map_err(|e| e.to_string())?;
    Ok("Worker started successfully".to_string())
}

/// Stop the Python worker process
#[tauri::command]
async fn stop_worker(state: State<'_, AppState>) -> Result<String, String> {
    let mut manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
    manager.stop().map_err(|e| e.to_string())?;
    Ok("Worker stopped successfully".to_string())
}

/// Get the current worker status
#[tauri::command]
fn get_worker_status(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
    Ok(manager.get_status())
}

/// Set the API endpoint (local, remote, or home server)
#[tauri::command]
fn set_api_endpoint(endpoint: String, state: State<'_, AppState>) -> Result<String, String> {
    let mut manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
    manager.set_endpoint(&endpoint);
    Ok(format!("API endpoint set to: {}", endpoint))
}

/// Get data paths for user-data-enc and tb-mods
#[tauri::command]
fn get_data_paths(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
    Ok(manager.get_data_paths())
}

/// Check if local worker is available (health check)
#[tauri::command]
async fn check_worker_health(state: State<'_, AppState>) -> Result<bool, String> {
    let manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
    Ok(manager.is_healthy())
}

/// Get the current API URLs (for frontend configuration)
#[tauri::command]
fn get_api_urls(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "api_url": manager.get_api_url(),
        "ws_url": manager.get_ws_url(),
        "is_remote": manager.is_remote(),
    }))
}

/// Save settings to secure storage
#[tauri::command]
async fn save_settings(settings: serde_json::Value) -> Result<(), String> {
    let config_dir = dirs::config_dir()
        .ok_or_else(|| "Could not find config directory".to_string())?;
    let settings_path = config_dir.join("toolbox").join("settings.json");

    // Create directory if it doesn't exist
    if let Some(parent) = settings_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let settings_str = serde_json::to_string_pretty(&settings)
        .map_err(|e| e.to_string())?;
    std::fs::write(&settings_path, settings_str).map_err(|e| e.to_string())?;

    log::info!("[Settings] Saved to {:?}", settings_path);
    Ok(())
}

/// Load settings from storage
#[tauri::command]
async fn load_settings() -> Result<serde_json::Value, String> {
    let config_dir = dirs::config_dir()
        .ok_or_else(|| "Could not find config directory".to_string())?;
    let settings_path = config_dir.join("toolbox").join("settings.json");

    if settings_path.exists() {
        let settings_str = std::fs::read_to_string(&settings_path)
            .map_err(|e| e.to_string())?;
        let settings: serde_json::Value = serde_json::from_str(&settings_str)
            .map_err(|e| e.to_string())?;
        Ok(settings)
    } else {
        // Return empty object if no settings file exists
        Ok(serde_json::json!({}))
    }
}

// ============================================================================
// Mode Management Commands (Desktop only)
// ============================================================================

/// The one way to change the mode: page, hotkey and tray. `target` None: the other one.
async fn change_mode(app: &tauri::AppHandle, target: Option<AppMode>) -> Result<AppMode, String> {
    let state = app.state::<AppState>();
    let (target, current) = {
        let mut manager = state.mode_manager.lock().map_err(|e| e.to_string())?;
        if manager.is_animating() {
            return Err("Animation already running".to_string());
        }
        manager.set_animating(true);
        (target.unwrap_or(manager.get_toggle_target()), manager.get_current_mode())
    };
    let settings = state.hud_settings.lock().map(|s| s.clone()).map_err(|e| e.to_string());
    let result = match settings {
        Ok(mut settings) => switch_mode_animated(target, current, app, &mut settings).await.map(|_| settings),
        Err(e) => Err(e),
    };

    let mut manager = state.mode_manager.lock().map_err(|e| e.to_string())?;
    manager.set_animating(false);
    let settings = result?;
    manager.set_current_mode(target);
    // the position of the app window is saved in there
    if let Ok(mut saved) = state.hud_settings.lock() {
        *saved = settings;
    }
    Ok(target)
}

/// Switch between App and HUD mode (Desktop only)
#[tauri::command]
async fn switch_mode(mode: String, app: tauri::AppHandle) -> Result<String, String> {
    let target = AppMode::from_str(&mode)
        .ok_or_else(|| format!("Invalid mode: {}. Use 'app' or 'hud'", mode))?;
    change_mode(&app, Some(target)).await?;
    Ok(format!("Switched to {} mode", mode))
}

/// Get current mode
#[tauri::command]
fn get_current_mode(state: State<'_, AppState>) -> Result<String, String> {
    let mode_manager = state.mode_manager.lock().map_err(|e| e.to_string())?;
    Ok(mode_manager.get_current_mode().as_str().to_string())
}

/// Toggle between App and HUD mode
#[tauri::command]
async fn toggle_mode(app: tauri::AppHandle) -> Result<String, String> {
    let target = change_mode(&app, None).await?;
    Ok(format!("Toggled to {} mode", target.as_str()))
}

/// Get HUD settings
#[tauri::command]
fn get_hud_settings(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let settings = state.hud_settings.lock().map_err(|e| e.to_string())?;
    serde_json::to_value(&*settings).map_err(|e| e.to_string())
}

/// Save HUD position (from drag)
#[tauri::command]
async fn save_hud_position(
    x: i32,
    y: i32,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut settings = state.hud_settings.lock().map_err(|e| e.to_string())?;
    settings.set_position(x, y)?;
    log::info!("[HUD] Position saved: ({}, {})", x, y);
    Ok(())
}

/// Set HUD opacity (live update, 0.1-1.0)
#[tauri::command]
async fn set_hud_opacity(
    opacity: f32,
    app: tauri::AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut settings = state.hud_settings.lock().map_err(|e| e.to_string())?;
    settings.set_opacity(opacity)?;

    // Emit event to HUD window to update CSS opacity
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    if let Some(hud_window) = app.get_webview_window("hud") {
        hud_window
            .emit("hud-opacity-changed", settings.opacity)
            .map_err(|e| format!("Failed to emit opacity event: {}", e))?;
    }

    #[cfg(any(target_os = "android", target_os = "ios"))]
    let _ = app;

    Ok(())
}

/// Check if running on mobile
#[tauri::command]
fn is_mobile() -> bool {
    cfg!(any(target_os = "android", target_os = "ios"))
}

/// Check if HUD mode is available (Desktop only)
#[tauri::command]
fn is_hud_available() -> bool {
    cfg!(not(any(target_os = "android", target_os = "ios")))
}

/// Set animation steps for mode transitions
#[tauri::command]
async fn set_animation_steps(
    steps: u32,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut settings = state.hud_settings.lock().map_err(|e| e.to_string())?;
    settings.set_animation_steps(steps)?;
    log::info!("[HUD] Animation steps set to: {}", steps);
    Ok(())
}

/// Set animation delay for mode transitions
#[tauri::command]
async fn set_animation_delay(
    delay_ms: u32,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut settings = state.hud_settings.lock().map_err(|e| e.to_string())?;
    settings.set_animation_delay(delay_ms)?;
    log::info!("[HUD] Animation delay set to: {}ms", delay_ms);
    Ok(())
}

/// Set selected MiniUI app (legacy - now used for HUD function)
#[tauri::command]
async fn set_selected_miniui_app(
    app_name: Option<String>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut settings = state.hud_settings.lock().map_err(|e| e.to_string())?;
    settings.set_selected_miniui_app(app_name.clone())?;
    log::info!("[HUD] Selected HUD function: {:?}", app_name);
    Ok(())
}

/// Get selected MiniUI app (legacy - now used for HUD function)
#[tauri::command]
fn get_selected_miniui_app(state: State<'_, AppState>) -> Result<Option<String>, String> {
    let settings = state.hud_settings.lock().map_err(|e| e.to_string())?;
    Ok(settings.get_selected_miniui_app())
}

/// Get all HUD functions from ToolBox API
#[tauri::command]
async fn get_hud_functions(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let api_url = {
        let manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
        manager.get_api_url()
    };

    let client = reqwest::Client::new();
    let url = format!("{}/api/CloudM/get_hud_functions", api_url);

    match client.post(&url)
        .header("Content-Type", "application/json")
        .send()
        .await
    {
        Ok(response) => {
            if response.status().is_success() {
                match response.json::<serde_json::Value>().await {
                    Ok(json) => {
                        // Extract the data from the result structure
                        if let Some(result) = json.get("result") {
                            if let Some(data) = result.get("data") {
                                return Ok(data.clone());
                            }
                        }
                        // Fallback: return the whole response
                        Ok(json)
                    }
                    Err(e) => Err(format!("Failed to parse response: {}", e))
                }
            } else {
                Err(format!("API returned status: {}", response.status()))
            }
        }
        Err(e) => Err(format!("Failed to fetch HUD functions: {}", e))
    }
}

/// Call a HUD function and return its HTML content
#[tauri::command]
async fn call_hud_function(
    mod_name: String,
    func_name: String,
    state: State<'_, AppState>,
) -> Result<String, String> {
    let api_url = {
        let manager = state.worker_manager.lock().map_err(|e| e.to_string())?;
        manager.get_api_url()
    };

    let client = reqwest::Client::new();
    let url = format!("{}/api/{}/{}", api_url, mod_name, func_name);

    match client.get(&url).send().await {
        Ok(response) => {
            if response.status().is_success() {
                // Check content type
                let content_type = response.headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");

                if content_type.contains("text/html") {
                    // Direct HTML response
                    response.text().await.map_err(|e| e.to_string())
                } else {
                    // JSON response - extract HTML from result
                    match response.json::<serde_json::Value>().await {
                        Ok(json) => {
                            // Try to extract HTML from various response formats
                            if let Some(result) = json.get("result") {
                                if let Some(data) = result.get("data") {
                                    if let Some(html) = data.as_str() {
                                        return Ok(html.to_string());
                                    }
                                }
                            }
                            // Fallback: stringify the JSON
                            Ok(format!("<pre>{}</pre>", serde_json::to_string_pretty(&json).unwrap_or_default()))
                        }
                        Err(e) => Err(format!("Failed to parse response: {}", e))
                    }
                }
            } else {
                Err(format!("API returned status: {}", response.status()))
            }
        }
        Err(e) => Err(format!("Failed to call HUD function: {}", e))
    }
}

// ============================================================================
// The tray (tb_core/tray) is a process of the ToolBox. The app has no icon of its own:
// it announces itself at localUI and does what the menu of the tray asks for.
// ============================================================================

/// For localUI on this machine: no proxy, and no time limit, because the event stream stays open.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn local_client() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder().no_proxy().build()
}

/// The program the tray starts the app with. Inside an AppImage `current_exe` is a mount that is gone later.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn own_program() -> String {
    std::env::var("APPIMAGE").ok().filter(|p| !p.is_empty()).unwrap_or_else(|| {
        std::env::current_exe().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
    })
}

/// Stays connected to GET /tray/events. As long as it is, the tray shows the app as running.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn subscribe_tray_events(app: tauri::AppHandle) {
    use futures_util::StreamExt;
    use std::time::Duration;

    tauri::async_runtime::spawn(async move {
        loop {
            // every time anew: localUI may come back on another port
            let answer = match local_client() {
                Ok(client) => client
                    .get(format!("{}/tray/events", worker_manager::local_ui_url()))
                    .header("X-ToolBox-App", app.package_info().version.to_string())
                    .header("X-ToolBox-Exe", own_program().as_bytes())
                    .header("X-ToolBox-Pid", std::process::id().to_string())
                    .send()
                    .await,
                Err(e) => Err(e),
            };
            match answer {
                Ok(resp) if resp.status().is_success() => {
                    log::info!("[Tray] connected");
                    let mut stream = resp.bytes_stream();
                    let mut buf: Vec<u8> = Vec::new();
                    while let Some(Ok(bytes)) = stream.next().await {
                        // only whole frames become text: a chunk may end inside a character
                        buf.extend_from_slice(&bytes);
                        while let Some(end) = buf.windows(2).position(|w| w == b"\n\n") {
                            let frame: Vec<u8> = buf.drain(..end + 2).collect();
                            apply_tray_event(&app, &String::from_utf8_lossy(&frame));
                        }
                    }
                    log::info!("[Tray] connection ended");
                }
                Ok(resp) => log::warn!("[Tray] {} for /tray/events", resp.status()),
                Err(e) => log::debug!("[Tray] localUI is not there: {}", e),
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    });
}

/// Is there an icon in the bar, or will there be one? Without it nobody gets a closed window back.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
async fn icon_there() -> bool {
    let answer = async {
        local_client()?
            .get(format!("{}/tray/state", worker_manager::local_ui_url()))
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await?
            .json::<serde_json::Value>()
            .await
    };
    matches!(answer.await, Ok(state) if state["icon"] == true)
}

/// T12/F12: Update-Check 15s nach Start (nur Desktop, nie fatal).
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn spawn_update_check(app: tauri::AppHandle) {
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(15)).await;
        use tauri_plugin_updater::UpdaterExt;
        let Ok(updater) = app.updater() else {
            log::warn!("[Updater] updater unavailable");
            return;
        };
        match updater.check().await {
            Ok(Some(update)) => {
                log::info!("[Updater] update {} available - installing", update.version);
                if let Err(e) = update
                    .download_and_install(|_, _| {}, || {})
                    .await
                {
                    log::warn!("[Updater] install failed: {e}");
                    return;
                }
                log::info!("[Updater] installed - restarting");
                app.restart();
            }
            Ok(None) => log::info!("[Updater] app is up to date"),
            Err(e) => log::warn!("[Updater] check failed: {e}"),
        }
    });
}

#[derive(Debug, PartialEq)]
enum TrayEvent {
    OpenUrl { url: String, target: String },
    App(String),
    Other,
}

fn read_tray_event(frame: &str) -> TrayEvent {
    let Some(data) = frame.lines().find_map(|l| l.strip_prefix("data: ")) else {
        return TrayEvent::Other;
    };
    let event: serde_json::Value = serde_json::from_str(data).unwrap_or_default();
    match (event["type"].as_str(), event["url"].as_str(), event["do"].as_str()) {
        (Some("open_url"), Some(url), _) => TrayEvent::OpenUrl {
            url: url.to_string(),
            target: event["target"].as_str().unwrap_or("main").to_string(),
        },
        (Some("app"), _, Some(what)) => TrayEvent::App(what.to_string()),
        _ => TrayEvent::Other,
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn apply_tray_event(app: &tauri::AppHandle, frame: &str) {
    let event = read_tray_event(frame);
    let app = app.clone();
    // not in the reading loop: an animation or a new window must not hold up the next event
    tauri::async_runtime::spawn(async move {
        match event {
            TrayEvent::OpenUrl { url, target } => navigate_or_create_window(&app, &target, &url),
            TrayEvent::App(what) => {
                log::info!("[Tray] app: {}", what);
                let done = match what.as_str() {
                    "show" => show_app(&app).await,
                    "mode_app" => set_mode(&app, AppMode::App).await,
                    "mode_hud" => set_mode(&app, AppMode::Hud).await,
                    "quit" => {
                        if let Ok(mut manager) = app.state::<AppState>().worker_manager.lock() {
                            let _ = manager.stop();
                        }
                        app.exit(0);
                        Ok(())
                    }
                    _ => Err("unknown".to_string()),
                };
                if let Err(e) = done {
                    log::error!("[Tray] {} failed: {}", what, e);
                }
            }
            TrayEvent::Other => {}
        }
    });
}

/// "Open ToolBox": out of the HUD, and with a new window if the old one was closed.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
async fn show_app(app: &tauri::AppHandle) -> Result<(), String> {
    set_mode(app, AppMode::App).await?;
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        window.show().map_err(|e| e.to_string())?;
        window.set_focus().map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The change of mode needs both windows; after closing or a minimized start they are missing.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
async fn set_mode(app: &tauri::AppHandle, mode: AppMode) -> Result<(), String> {
    if app.get_webview_window("main").is_none() {
        open_dashboard(app, &worker_manager::local_ui_url());
    }
    if app.get_webview_window("hud").is_none() {
        build_hud_window(app).map_err(|e| e.to_string())?;
    }
    change_mode(app, Some(mode)).await.map(|_| ())
}

/// The HUD, hidden until the mode changes.
#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn build_hud_window(app: &tauri::AppHandle) -> tauri::Result<()> {
    let settings = HudSettings::load();
    let builder = WebviewWindowBuilder::new(app, "hud", WebviewUrl::App("hud.html".into()))
        .title("SimpleCore HUD")
        .inner_size(settings.width as f64, settings.height as f64)
        .decorations(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .visible(false);
    // transparent() is not available on macOS
    #[cfg(not(target_os = "macos"))]
    let builder = builder.transparent(true);
    builder.build().map(|_| ())
}

/// Open `url` in the Tauri dashboard window; fall back to the system browser
/// when no webview window exists and none can be created.
fn open_dashboard(app: &tauri::AppHandle, url: &str) {
    navigate_or_create_window(app, "main", url);
    if app.get_webview_window("main").is_none() {
        log::warn!("[Tray] no webview window — opening system browser");
        open_in_browser(url);
    }
}

fn open_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    let spawned = std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let spawned = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let spawned = std::process::Command::new("xdg-open").arg(url).spawn();

    if let Err(e) = spawned {
        log::error!("[Tray] browser open failed for {}: {}", url, e);
    }
}

fn navigate_or_create_window(app: &tauri::AppHandle, target: &str, url: &str) {
    use tauri::{WebviewUrl, WebviewWindowBuilder, Manager};

    // If the window already exists, navigate it. Otherwise create one with the URL.
    if let Some(window) = app.get_webview_window(target) {
        // Use eval to set window.location — works for external URLs
        let safe = url.replace('"', "\\\"");
        let _ = window.eval(&format!("window.location.href = \"{}\";", safe));
        let _ = window.show();
        let _ = window.set_focus();
        log::info!("[Tray] navigated '{}' -> {}", target, url);
    } else {
        match url::Url::parse(url) {
            Ok(parsed) => {
                let builder = WebviewWindowBuilder::new(
                    app, target, WebviewUrl::External(parsed),
                )
                    .title("SimpleCore — ToolBox")
                    .inner_size(1200.0, 800.0)
                    .min_inner_size(800.0, 600.0)
                    .center()
                    .decorations(true)
                    .resizable(true);
                match builder.build() {
                    Ok(_) => log::info!("[Tray] created window '{}' -> {}", target, url),
                    Err(e) => log::error!("[Tray] window create failed: {}", e),
                }
            }
            Err(e) => log::error!("[Tray] invalid URL '{}': {}", url, e),
        }
    }
}

// ============================================================================
// Global Hotkey Setup (Desktop only)
// ============================================================================

#[cfg(not(any(target_os = "android", target_os = "ios")))]
fn setup_global_hotkey(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut};

    let shortcut = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::Space);
    let app_handle = app.handle().clone();

    app.global_shortcut().on_shortcut(shortcut, move |_app, _shortcut, _event| {
        log::info!("[Hotkey] Ctrl+Shift+Space pressed");

        let handle = app_handle.clone();
        tauri::async_runtime::spawn(async move {
            if let Err(e) = change_mode(&handle, None).await {
                log::error!("[Hotkey] Mode switch failed: {}", e);
            }
        });
    })?;

    app.global_shortcut().register(shortcut)?;
    log::info!("[Hotkey] Ctrl+Shift+Space registered for mode toggle");
    Ok(())
}

// ============================================================================
// Startup Mode Detection
// ============================================================================

/// Check if app was started in minimized/silent mode (e.g., from autostart)
fn is_minimized_start() -> bool {
    std::env::args().any(|arg| arg == "--minimized" || arg == "--silent" || arg == "--background")
}

// ============================================================================
// Main Application Entry
// ============================================================================

/// Ziel des Bootstrap-Routings.
#[derive(Debug, Clone)]
enum LaunchTarget {
    /// local-ui URL oeffnen (Running oder erfolgreich gestartet).
    LocalUi { url: String },
    /// Kaltstart: installer.html im Tauri-Window.
    NotInstalled,
    /// Installiert, aber Start fehlgeschlagen (Fehlerseite statt black screen).
    Error { reason: String },
}

/// Bootstrap-Routing (W1a): Entscheidet beim sichtbaren Start, welches
/// Fenster geoeffnet wird - local-ui (Running/InstalledStopped) oder der
/// Kaltstart-Installer (NotInstalled). Sidecar-Start bleibt im setup()
/// (existierendes Verhalten); hier nur Zustandsermittlung + Navigation.
async fn bootstrap_target() -> LaunchTarget {
    let base = worker_manager::local_ui_url();
    if launch::probe_health(&base).await {
        // Reihenfolge wichtig: State lesen, waehrend 8467 antwortet.
        let route = launch::target_route(&base).await;
        return LaunchTarget::LocalUi { url: format!("{}{}", base, route) };
    }

    if launch::tb_on_path() {
        if let Err(e) = launch::start_background() {
            log::warn!("[Launch] background start failed: {}", e);
        }
        if launch::wait_until_running(&base, 120).await {
            let route = launch::target_route(&base).await;
            return LaunchTarget::LocalUi { url: format!("{}{}", base, route) };
        }
        // TB installiert, aber Start schlaegt fehl -> Fehlerseite statt black screen.
        return LaunchTarget::Error { reason: "installed-stopped-timeout".into() };
    }

    LaunchTarget::NotInstalled
}

/// Core update before the app shows anything: when the app brings a core
/// build that differs from the installed one (build id, not version number),
/// stop the workers and reinstall the bundled wheel in place. Never fatal:
/// on any problem the installed core simply starts as it is.
async fn update_core_if_needed(app: &tauri::AppHandle) {
    let bundled = app
        .path()
        .resource_dir()
        .ok()
        .and_then(|d| installer::bundled_build_id(&d));
    let Some(install_dir) = launch::find_installation() else {
        return; // not installed: the cold-start installer is responsible
    };
    let installed = installer::installed_build_id(&install_dir);
    if !installer::core_update_needed(bundled.as_deref(), installed.as_deref()) {
        log::info!("[CoreUpdate] up to date (build {:?})", installed);
        return;
    }
    log::info!(
        "[CoreUpdate] installed build {:?} != bundled {:?} - updating {}",
        installed,
        bundled,
        install_dir.display()
    );
    // Files of a running core are locked on Windows: stop it first and wait.
    let base = worker_manager::local_ui_url();
    if launch::probe_health(&base).await {
        launch::stop_workers(&install_dir);
        if !launch::wait_until_stopped(&base, 30).await {
            log::warn!("[CoreUpdate] core still running after stop - update skipped");
            return;
        }
    }
    let handle = app.clone();
    let dir = install_dir.clone();
    match tauri::async_runtime::spawn_blocking(move || installer::run_core_update(&handle, &dir)).await {
        Ok(Ok(true)) => log::info!("[CoreUpdate] done"),
        Ok(Ok(false)) => log::warn!("[CoreUpdate] installer reported failure (see install.log)"),
        Ok(Err(e)) => log::warn!("[CoreUpdate] installer failed: {e}"),
        Err(e) => log::warn!("[CoreUpdate] task failed: {e}"),
    }
}

/// Bootstrap im Hintergrund ausfuehren und Fenster entsprechend routing:
/// LocalUi -> main (loading.html) navigiert auf local-ui URL;
/// NotInstalled/Error -> eigenes "installer"-Fenster mit Initial-Load auf
/// web/installer/index.html (R14: withGlobalTauri injiziert IPC nur beim
/// Initial-Load zuverlaessig; R15: installierte Nutzer sehen nur die
/// Loading-Page statt Installer-Flash).
fn spawn_bootstrap(app: tauri::AppHandle) {
    tauri::async_runtime::spawn(async move {
        update_core_if_needed(&app).await;
        let target = bootstrap_target().await;
        log::info!("[Launch] bootstrap target: {:?}", target);
        match &target {
            LaunchTarget::LocalUi { url } => {
                navigate_or_create_window(&app, "main", url);
            }
            LaunchTarget::NotInstalled | LaunchTarget::Error { .. } => {
                if let LaunchTarget::Error { reason } = &target {
                    log::error!("[Launch] bootstrap error: {}", reason);
                }
                // Main-Fenster (loading) nur VERSTECKEN: close() wuerde
                // CloseRequested->manager.stop() ausloesen (Sidecar tot) und
                // bei Fensterlosigkeit den App-Exit triggern. Hidden-Fenster
                // haelt die App am Leben; das Tray ("ToolBox oeffnen") + loading-Self-Poll
                // heben es spaeter wieder (loading.html pollt 8467 und
                // navigiert selbst zur local-ui).
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.hide();
                }
                // Wizard in eigenem Fenster mit App-URL als Initial-Load ->
                // IPC-Injektion garantiert (R14 Root-Cause #2).
                let mut builder = tauri::WebviewWindowBuilder::new(
                    &app,
                    "installer",
                    WebviewUrl::App("web/installer/index.html".into()),
                )
                .title("ToolBoxV2 Installation")
                .inner_size(1000.0, 720.0)
                .min_inner_size(800.0, 600.0)
                .center()
                .resizable(true);
                #[cfg(target_os = "windows")]
                {
                    builder = builder.use_https_scheme(true);
                }
                if let Err(e) = builder.build() {
                    log::error!("[Launch] installer window failed: {e}");
                    // Fallback: Wizard via eval ins Main-Fenster (IPC evtl.
                    // fehlend -> HTML-Fatal-Gate (R14 Fix b) faengt Fake-Done).
                    if let Some(win) = app.get_webview_window("main") {
                        let _ = win.show();
                        let _ = win.eval(
                            "window.location.replace('web/installer/index.html');",
                        );
                    }
                } else {
                    // R16 White-Screen-Fix: Core-Watcher. Nach der Installation
                    // (oder bei spaeterem manuellen TB-Start) den Core hochfahren
                    // und das hidden Main-Fenster zeigen; loading.html navigiert
                    // dann selbst auf die local-ui. Installer-Fenster verstecken.
                    let wapp = app.clone();
                    let base = worker_manager::local_ui_url();
                    tauri::async_runtime::spawn(async move {
                        let mut started = false;
                        for _ in 0..3600u32 {
                            if launch::probe_health(&base).await {
                                if let Some(m) = wapp.get_webview_window("main") {
                                    let _ = m.show();
                                    let _ = m.set_focus();
                                }
                                if let Some(i) = wapp.get_webview_window("installer") {
                                    let _ = i.hide();
                                }
                                log::info!("[Launch] core online - main shown");
                                break;
                            }
                            if !started && launch::tb_on_path() {
                                if let Err(e) = launch::start_background() {
                                    log::warn!("[Launch] post-install start: {e}");
                                }
                                started = true;
                            }
                            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                        }
                    });
                }
            }
        }
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let worker_manager = WorkerManager::new();
    let start_minimized = is_minimized_start();

    if start_minimized {
        log::info!("[Setup] Starting in minimized/tray-only mode");
    }

    let mut builder = tauri::Builder::default()
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build());

    // Add autostart plugin for desktop platforms (Windows, macOS, Linux)
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    {
        use tauri_plugin_autostart::MacosLauncher;
        // Register with --minimized argument so autostart launches in tray-only mode
        // MacosLauncher::LaunchAgent is used on macOS, ignored on Windows/Linux
        builder = builder.plugin(
            tauri_plugin_autostart::init(
                MacosLauncher::LaunchAgent,
                Some(vec!["--minimized"]),
            )
        );
        builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    }

    builder
        .manage(AppState {
            worker_manager: Mutex::new(worker_manager),
            mode_manager: Mutex::new(ModeManager::new()),
            hud_settings: Mutex::new(HudSettings::load()),
        })
        .invoke_handler(tauri::generate_handler![
            // Existing commands
            greet,
            start_worker,
            stop_worker,
            get_worker_status,
            set_api_endpoint,
            get_data_paths,
            check_worker_health,
            get_api_urls,
            // Installer (Kaltstart-Install, P1)
            installer::run_install,
            installer::cancel_install,
            save_settings,
            load_settings,
            // Mode management commands
            switch_mode,
            get_current_mode,
            toggle_mode,
            get_hud_settings,
            save_hud_position,
            set_hud_opacity,
            is_mobile,
            is_hud_available,
            // Animation settings
            set_animation_steps,
            set_animation_delay,
            // MiniUI app selection (legacy, now used for HUD functions)
            set_selected_miniui_app,
            get_selected_miniui_app,
            // HUD functions API
            get_hud_functions,
            call_hud_function,
            // Autostart commands
            is_autostart_enabled,
            set_autostart,
            is_started_minimized,
        ])
        .setup(move |app| {
            #[cfg(not(any(target_os = "android", target_os = "ios")))]
            {
                // Only create visible windows if NOT started minimized
                if !start_minimized {
                    // Create main window
                    // R15: Initial-URL = neutrale Loading-Page. Verhindert den
                    // Installer-Flash fuer installierte Nutzer (Wizard 1s sichtbar
                    // -> Mainpage = verwirrend). spawn_bootstrap() entscheidet:
                    // LocalUi -> Mainpage (eval-Navigation, IPC irrelevant da http)
                    // NotInstalled -> eigenes "installer"-Fenster mit Initial-Load
                    // (withGlobalTauri injiziert IPC nur beim Initial-Load
                    // zuverlaessig, R14 Root-Cause #2).
                    let mut window_builder = WebviewWindowBuilder::new(
                        app,
                        "main",
                        WebviewUrl::App("loading.html".into()),
                    )
                    .title("SimpleCore - ToolBoxV2")
                    .inner_size(1200.0, 800.0)
                    .min_inner_size(800.0, 600.0)
                    .center()
                    .decorations(true)
                    .resizable(true);

                    #[cfg(target_os = "windows")]
                    {
                        window_builder = window_builder.use_https_scheme(true);
                    }

                    match window_builder.build() {
                        Ok(_) => log::info!("[Setup] Main window created"),
                        Err(e) => log::error!("[Setup] Failed to create main window: {}", e),
                    }

                    match build_hud_window(app.handle()) {
                        Ok(_) => log::info!("[Setup] HUD window created (hidden)"),
                        Err(e) => log::error!("[Setup] Failed to create HUD window: {}", e),
                    }
                } else {
                    log::info!("[Setup] Minimized start - no windows created, tray-only mode");
                }

                // Always setup global hotkey
                if let Err(e) = setup_global_hotkey(app) {
                    log::error!("[Setup] Failed to setup global hotkey: {}", e);
                }

                // Always auto-start worker (needed for background operation)
                let state = app.state::<AppState>();
                let mut manager = state.worker_manager.lock().unwrap();
                manager.set_app_handle(app.handle().clone());

                if let Err(e) = manager.start() {
                    log::warn!("[Setup] Failed to auto-start worker: {} (will use remote)", e);
                }
                drop(manager);
                subscribe_tray_events(app.handle().clone());
                // W1a: Bootstrap-Routing (local-ui vs installer.html vs Fehlerseite)
                spawn_bootstrap(app.handle().clone());
                // T12/F12: App-Update-Check nach dem Start
                spawn_update_check(app.handle().clone());
            }

            #[cfg(any(target_os = "android", target_os = "ios"))]
            {
                log::info!("[Setup] Mobile platform detected - no HUD mode");
            }

            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                // Secondary windows (HUD, views opened by the tray) must never take the
                // worker down with them; only closing the main window shuts down.
                if window.label() == "installer" {
                    // R16 White-Screen-Fix: Installer zu -> main (loading) zeigen.
                    // loading.html pollt 8467 und navigiert auf local-ui sobald
                    // der Core laeuft (Core-Watcher startet ihn ggf.).
                    api.prevent_close();
                    let _ = window.hide();
                    if let Some(m) = window.app_handle().get_webview_window("main") {
                        let _ = m.show();
                        let _ = m.set_focus();
                    }
                    return;
                }
                if window.label() != "main" {
                    api.prevent_close();
                    let _ = window.hide();
                    return;
                }
                let state = window.state::<AppState>();
                if let Ok(mut manager) = state.worker_manager.lock() {
                    let _ = manager.stop();
                };
                // The hidden HUD window keeps the app alive. That is right as long as the tray
                // can bring it back; without an icon the app would stay on unseen.
                #[cfg(not(any(target_os = "android", target_os = "ios")))]
                {
                    let app = window.app_handle().clone();
                    tauri::async_runtime::spawn(async move {
                        if !icon_there().await {
                            log::info!("[Tray] no icon, the app ends with its window");
                            app.exit(0);
                        }
                    });
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

// ============================================================================
// Autostart Commands
// ============================================================================

/// Check if autostart is enabled (Desktop only: Windows, macOS, Linux)
#[tauri::command]
#[cfg(not(any(target_os = "android", target_os = "ios")))]
async fn is_autostart_enabled(app: tauri::AppHandle) -> Result<bool, String> {
    use tauri_plugin_autostart::ManagerExt;
    app.autolaunch()
        .is_enabled()
        .map_err(|e| format!("Failed to check autostart: {}", e))
}

#[tauri::command]
#[cfg(any(target_os = "android", target_os = "ios"))]
async fn is_autostart_enabled(_app: tauri::AppHandle) -> Result<bool, String> {
    Ok(false) // Not supported on mobile platforms
}

/// Enable or disable autostart (Desktop only: Windows, macOS, Linux)
#[tauri::command]
#[cfg(not(any(target_os = "android", target_os = "ios")))]
async fn set_autostart(app: tauri::AppHandle, enabled: bool) -> Result<(), String> {
    use tauri_plugin_autostart::ManagerExt;
    let autostart = app.autolaunch();

    if enabled {
        autostart.enable().map_err(|e| format!("Failed to enable autostart: {}", e))
    } else {
        autostart.disable().map_err(|e| format!("Failed to disable autostart: {}", e))
    }
}

#[tauri::command]
#[cfg(any(target_os = "android", target_os = "ios"))]
async fn set_autostart(_app: tauri::AppHandle, _enabled: bool) -> Result<(), String> {
    Err("Autostart not supported on mobile platforms".to_string())
}

/// Check if app was started in minimized mode
#[tauri::command]
fn is_started_minimized() -> bool {
    is_minimized_start()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tray_events_are_understood() {
        let read = |data: &str| read_tray_event(&format!("event: message\ndata: {data}"));
        assert_eq!(read(r#"{"type":"app","do":"mode_hud"}"#), TrayEvent::App("mode_hud".into()));
        assert_eq!(
            read(r#"{"type":"open_url","url":"http://127.0.0.1:1/x"}"#),
            TrayEvent::OpenUrl { url: "http://127.0.0.1:1/x".into(), target: "main".into() }
        );
        assert_eq!(read(r#"{"type":"status","workers":{}}"#), TrayEvent::Other);
        assert_eq!(read("no json"), TrayEvent::Other);
        assert_eq!(read_tray_event(": ping"), TrayEvent::Other);
    }
}
