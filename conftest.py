"""
Root conftest.py for ToolBoxV2 test suite.

Provides:
- Custom pytest markers
- pytest_plugins declaration (must live here, not in sub-conftest)
- Automatic mocking for external services (MinIO, LiteLLM/Ollama) in CI

Environment Variables:
    CI: Set to 'true' in GitHub Actions → enables automatic mocking
    MOCK_EXTERNAL_SERVICES: Set to 'true' to force mocking regardless of CI
"""

import os
import sys
import tempfile
from typing import Dict
from unittest.mock import MagicMock

import pytest

# ===========================================================================
# Testeingang `tb --test`: Namespace (docs/devdocs/tb_way/testen/specs.md §3, §9)
# Eine Tabelle, ein Ort. Testdateien bleiben reines unittest: Bereich und Stufe
# setzt diese Datei als Marker (area_<name>, slow, online).
# ===========================================================================

SLOW_LIMIT_S = 2.0
TIERS = ("fast", "slow", "online")

# Bereich -> repo-relative Pfade (Ordner oder Datei). Reihenfolge = Default-Reihenfolge.
AREAS = {
    "core": ("toolboxv2/tests/test_core", "toolboxv2/tests/test_gitignore.py",
             "toolboxv2/tests/test_testumgebung_isoliert.py"),
    "mini": ("toolboxv2/tests/test_mini",),
    # tb_web (specs §17): eigener Prozess, echte Ports und Kindprozesse
    "web": ("toolboxv2/tests/test_web", "toolboxv2/tb_web/tests", "toolboxv2/mods/Minu/tests"),
    "isaa": ("toolboxv2/tests/test_isaa", "tests/test_isaa",
             "toolboxv2/mods/isaa/base/IntelligentRateLimiter/test_gateway.py",
             "toolboxv2/mods/isaa/base/IntelligentRateLimiter/zai_test.py",
             "toolboxv2/mods/isaa/extras/telegram_interface/tests",
             "toolboxv2/mods/isaa/extras/zen",
             "toolboxv2/mods/isaa/CodingAgent/project_dev_ui",
             "toolboxv2/mods/isaa/base/chain",
             "toolboxv2/mods/isaa/model_tool_test.py"),
    "clis": ("toolboxv2/tests/test_clis",),
    "exotic": ("toolboxv2/tests/test_exotic",),
    "manifest": ("toolboxv2/tb_manifest/tests",
                 "toolboxv2/tests/test_core/test_legacy_env_warning.py",
                 "toolboxv2/tests/test_core/test_tb_home_layout_clean.py",
                 "toolboxv2/tests/test_core/test_manifest_save_env_syntax.py",
                 "toolboxv2/tests/test_mini/test_manifest"),
    # Regel 11: alles, was den Logger startet, im eigenen Prozess (auch die tb_logger-Tests in test_core)
    "tb_logger": ("toolboxv2/tb_logger/tests",
                  "toolboxv2/tests/test_core/test_tb_logger_auth_case.py",
                  "toolboxv2/tests/test_core/test_tb_logger_d10_d11.py",
                  "toolboxv2/tests/test_core/test_tb_logger_handlers_restored.py",
                  "toolboxv2/tests/test_core/test_tb_logger_review_win.py",
                  "toolboxv2/tests/test_core/test_tb_logger_server_up_state.py",
                  "toolboxv2/tests/test_core/test_tb_logger_test_isolation.py",
                  "toolboxv2/tests/test_core/test_tb_logger_token_name.py",
                  "toolboxv2/tests/test_core/test_tb_logger_unwritable_home.py"),
    # tb_data (specs §16): eigener Prozess (Regel 11), App startet tb_data mit
    "data": ("toolboxv2/tb_data/tests", "toolboxv2/tests/test_data_umstellung"),
    # tb_com (specs §13): eigener Prozess, misst Zeiten und startet echte Kindprozesse
    "com": ("toolboxv2/tb_com/tests",),
    # tb_core/localUI (specs §10): lokale Oberflaeche + Terminal-Menue
    "localui": ("toolboxv2/tb_core/localUI/tests", "toolboxv2/tests/test_localui",
                "toolboxv2/tb_core/localCLI/tests", "toolboxv2/tb_core/cliAdapter/tests"),
    "container": ("toolboxv2/mods/ContainerManager/tests",),
    "isaa_loop": ("toolboxv2/mods/IsaaLoop/tests",),
    "isaa_ui": ("toolboxv2/mods/isaa/ui/tests",),
    "videoflow": ("toolboxv2/mods/videoFlow/tests/api",
                  "toolboxv2/mods/videoFlow/tests/engine/test_models.py",
                  "toolboxv2/mods/videoFlow/tests/engine/test_project_manager.py",
                  "toolboxv2/mods/videoFlow/tests/engine/generators/test_audio_generator.py",
                  "toolboxv2/mods/videoFlow/tests/engine/generators/test_html_generator.py",
                  "toolboxv2/mods/videoFlow/tests/engine/generators/test_image_generator.py",
                  "toolboxv2/mods/videoFlow/tests/engine/generators/test_story_generator.py",
                  "toolboxv2/mods/videoFlow/tests/engine/generators/test_video_generator.py"),
    # mit tb_core/tray (specs §9): das eine Tray, samt Wine und echter Leiste als Stufe online
    "desktop": ("tests/gui_tray", "toolboxv2/tb_core/tray/tests"),
    "repo": ("tests/test_compose_consistency.py",),
    "kurse": ("toolboxv2/mods/Kurse/tests",),
    "registry": ("tb-registry/tests",),
    "llm_gateway": ("llm-gateway/tests",),
}

# Bereiche mit eigener venv und eigenem pytest-Lauf: Bereich -> (Arbeitsordner, venv-Ordner).
OWN_RUN = {
    "registry": ("tb-registry", "tb-registry/.venv"),
    "llm_gateway": ("llm-gateway", "llm-gateway/.venv"),
}

# Bereiche im eigenen pytest-Prozess, gleiche venv (E21, README-Regel 11): tb_logger (D1);
# kurse ersetzt beim Import sys.modules["toolboxv2"] durch einen Stub (test_store.py);
# data: tb_data (Store-Cache, Poll-Thread, Uhr-Double) wie tb_logger.
# com: misst Umlaufzeiten zwischen echten Prozessen, vertraegt keine Nachbarn.
# web2: misst Antwortzeiten unter Last, vertraegt keine Nachbarn.
OWN_PROCESS = ("tb_logger", "kurse", "data", "com", "web")

# Bereiche ohne geteilten Zustand zwischen Tests (kein setUpClass, eigenes TB_HOME je Test): freie Worker
# nehmen einzelne Tests statt ganzer Dateien, sonst haengt der Lauf am Ende an der laengsten Datei.
SPREAD = ("com",)

# Nicht gesammelt (E15, F8/F9). Pfad -> Grund.
EXCLUDED = {
    "toolboxv2/mods/videoFlow/tests/engine/generators/test_pdf_generator.py": "F8: Extra reportlab fehlt",
    "toolboxv2/mods/videoFlow/tests/engine/generators/test_clip_generator.py": "F8: Extra cv2 fehlt",
    "toolboxv2/mods/videoFlow/tests/engine/pipeline/test_pipeline.py": "F8: Extra reportlab fehlt",
    "toolboxv2/mods/videoFlow/tests/engine/pipeline/test_steps.py": "F8: Extra reportlab fehlt",
    "toolboxv2/mods/isaa/base/IntelligentRateLimiter/test_minimax_provider.py": "F8: Extra litellm fehlt",
    "toolboxv2/mods/isaa/extras/toolkit/test_isis_login.py": "F8: IsisSession gibt es nicht mehr",
    "toolboxv2/mods/isaa/extras/toolkit/test_scraping.py": "F8: IsisSession gibt es nicht mehr",
    "tests/test_app/playwright_test/test_assets/test_email_witing_list.py": "F8: Playwright-Skript, kein pytest-Test",
    "toolboxv2/mods/TestWidget/wiget_test.py": "F9: enthaelt keine Tests",
    "toolboxv2/mods/isaa/extras/icli2/tests": "E15: check_*.py-Skripte, kein pytest-Test",
}

# Stufen: Nodeid-Praefixe (Ordner, Datei, Datei::Klasse, ganze Nodeid). Ohne Eintrag: fast.
# Erstbefuellung aus der Messung in OODA 1 (Aufruf-Phase >= 2 s).
ONLINE = frozenset({
    # tb_core/tray: Windows-Python in Wine, echte Tray-Leiste
    'toolboxv2/tb_core/tray/tests/test_real_app.py',            # Tauri app
    'toolboxv2/tb_core/tray/tests/test_live.py',                # Windows and macOS themselves
    'toolboxv2/tb_core/tray/tests/test_windows.py',
    'toolboxv2/tb_core/tray/tests/test_panel.py',
    'toolboxv2/tests/test_localui/test_all_functions.py',
    'toolboxv2/tests/test_localui/test_focus_flow.py',
    'toolboxv2/tests/test_localui/test_long_runs.py',
    'toolboxv2/tests/test_localui/test_mounted_apps.py',
    'toolboxv2/tests/test_localui/test_shell.py',
    'toolboxv2/tests/test_localui/test_ui_more.py',
    'toolboxv2/tests/test_localui/test_webrequest.py',
    'toolboxv2/tests/test_localui/test_workshop.py',
    'toolboxv2/tests/test_localui/test_cli_tunnel.py::BrowserTest',
    # isaa bench: echter Browser, Docker (baut beim ersten Lauf das Image)
    'toolboxv2/tests/test_isaa/test_base/test_bench/test_bench_browser.py',
    'toolboxv2/tests/test_isaa/test_base/test_bench/test_bench_docker.py',
    'toolboxv2/mods/IsaaLoop/tests/test_web_browser.py',
    'toolboxv2/tests/test_web/test_obs_browser.py',             # tb_web_push: OBS page in a real browser
    'toolboxv2/mods/isaa/base/IntelligentRateLimiter/test_gateway.py',
    'toolboxv2/mods/isaa/base/IntelligentRateLimiter/zai_test.py',
    'toolboxv2/mods/isaa/model_tool_test.py',
    'toolboxv2/tests/test_core/test_a3_betriebsbefunde.py',
    'toolboxv2/tests/test_core/test_a4_betriebsbefunde.py',
    'toolboxv2/tests/test_core/test_installer_smoke.py',
    'toolboxv2/tests/test_core/test_tray_daemon_integration.py::TestDaemonServiceE2EValidation',
    'toolboxv2/tests/test_core/test_wizard_e2e_http.py',
    'toolboxv2/tests/test_core/test_wp3_data_api_strecke.py',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestAutoDocFeatureLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestAutoFixFeatureLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestAutoTestFeatureLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestChainToolsFeatureLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestCodeExecutorFeatureLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestCoderToolsetFeatureLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestDesktopAutoFeatureLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestDocsFeatureLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestFeatureToolsLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestFullWebAutoFeature',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestSessionToolsLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestWebAgentToolsLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_performance_stability.py::TestAgentPerformance',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_session_tools.py::TestSessionToolsLive',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_dreamer/test_dreamer_e2e.py::TestDreamerE2E',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_self_agents_default_tool_set.py::TestSelfAgentLiveTools',
    'toolboxv2/tests/test_isaa/test_base/test_sandbox_backend.py::TestLiveRoundtrip',
    'toolboxv2/tests/test_isaa/test_icli2_widget_betrieb.py',
    'toolboxv2/tests/test_isaa/test_mcp/test_e2.py',
    'toolboxv2/tests/test_isaa/test_providers/test_performance_and_limiter.py::TestAgentPerformance',
    'toolboxv2/tests/test_mini/test_cloudm/test_cloudm_types.py::TestUserCreator',
    'toolboxv2/tests/test_mini/test_extras/test_blobs.py::TestBlobFileE2ECustomKey',
    'toolboxv2/tests/test_mini/test_extras/test_blobs.py::TestBlobStorageE2EMinIO',
    # tb_data Phase 5: echter lokaler MinIO (aus Quellcode gebaut), --from-minio
    'toolboxv2/tb_data/tests/test_migrate.py::MinioTest',
    # localUI: echter Browser
    'toolboxv2/tb_core/localUI/tests/test_browser.py',
    # localCLI: echter sshd
    'toolboxv2/tb_core/localCLI/tests/test_ssh.py',
})

SLOW = frozenset({
    # localUI: `tb local-ui`, Runner und Terminal-Menue als echte Unterprozesse
    'toolboxv2/tb_core/localUI/tests/test_server.py',
    'toolboxv2/tb_core/localUI/tests/test_start.py',
    'toolboxv2/tb_core/localUI/tests/test_paths.py',
    'toolboxv2/tb_core/localUI/tests/test_isaa.py',
    'toolboxv2/tb_core/localUI/tests/test_menu.py::TerminalTest',
    'toolboxv2/tests/test_localui/test_menu_more.py',
    'toolboxv2/tests/test_localui/test_ask_lock.py',
    'toolboxv2/tests/test_localui/test_cli_tunnel.py::TunnelTest',
    'toolboxv2/tests/test_localui/test_cli_tunnel.py::RefusedTest',
    'toolboxv2/tests/test_localui/test_cli_tunnel.py::HostTest',
    'toolboxv2/tests/test_localui/test_cli_tunnel.py::SessionTest',
    'toolboxv2/tests/test_localui/test_cli_tunnel.py::RepairTest',
    # localCLI, cliAdapter: `tb` im Pseudo-Terminal, Auftraege als echte Prozesse
    'toolboxv2/tb_core/localCLI/tests/test_calls.py',
    'toolboxv2/tb_core/localCLI/tests/test_jobs.py',
    'toolboxv2/tb_core/localCLI/tests/test_login.py',
    'toolboxv2/tb_core/localCLI/tests/test_pages.py',
    'toolboxv2/tb_core/localCLI/tests/test_run.py',
    'toolboxv2/tb_core/localCLI/tests/test_screen.py',
    'toolboxv2/tb_core/tray/tests/test_ensure.py',
    'toolboxv2/tb_core/tray/tests/test_menu.py',
    'toolboxv2/tb_core/tray/tests/test_quit.py',
    'toolboxv2/tb_core/tray/tests/test_cli.py',
    'toolboxv2/tb_core/tray/tests/test_app.py',
    'toolboxv2/tb_core/tray/tests/test_ways.py',
    'toolboxv2/tb_core/cliAdapter/tests/test_com_tool.py',
    'toolboxv2/tb_core/cliAdapter/tests/test_contract.py::CostTest',
    'toolboxv2/tb_core/cliAdapter/tests/test_logs_tool.py::LargeLogTest',
    # isaa bench: Befehl und Web-UI als echte Unterprozesse
    'toolboxv2/tests/test_isaa/test_base/test_bench/test_bench_laeufe.py',
    'toolboxv2/tests/test_isaa/test_base/test_bench/test_bench_web.py',
    'toolboxv2/tests/test_isaa/test_base/test_bench/test_bench_aufgaben.py::ValidateTest',
    # Code-Review: `tb -m review` als echter Befehl in einem Klon, dazu `tb --test` und Schein-Docker
    *(f"toolboxv2/tests/test_isaa/test_review/test_review_{f}.py" for f in ("env", "run", "proof", "fix")),
    # isaa loop: Befehl, Agent, git und Schein-Docker als echte Prozesse
    *(f"toolboxv2/mods/IsaaLoop/tests/{f}.py" for f in ("test_control", "test_doubles", "test_empty_start", "test_generator",
                                                        "test_generator_breaks", "test_parallel", "test_real_docker", "test_real_parallel",
                                                        "test_rounds", "test_source", "test_web", "test_team", "test_findings",
                                                        "test_limits", "test_models")),
    'toolboxv2/mods/IsaaLoop/tests/test_exchange.py::Files',
    # tb_data P5 (V4): seriell gemessen >= 1,5 s (Unterprozesse `tb data …`, Busy-Timeout, 3 Prozesse)
    'toolboxv2/tb_data/tests/test_cli.py',
    'toolboxv2/tb_data/tests/test_concurrency.py',
    'toolboxv2/tb_data/tests/test_keys.py::RekeyTest::test_rekey_is_audited_without_key_material',
    # tb_com P5 (V4): >= 1,3 s gemessen (Kindprozesse, Ausfaelle, Wartezeiten nach Spec)
    'toolboxv2/tb_com/tests/test_link.py',
    'toolboxv2/tb_com/tests/test_p6.py::ManifestInUseTest::test_broken_manifest_does_not_stop_the_bus',
    'toolboxv2/tb_com/tests/test_p6.py::HubLivesTest::test_hub_outlives_a_node_that_leaves_or_dies',
    'toolboxv2/tb_com/tests/test_cli.py',
    'toolboxv2/tb_com/tests/test_share.py',
    'toolboxv2/tb_com/tests/test_share_large.py::LargeShareTest::test_large_file_does_not_fill_the_ram',
    'toolboxv2/tb_com/tests/test_hub.py::LoadTest',
    'toolboxv2/tb_com/tests/test_hub.py::FailoverTest',
    'toolboxv2/tb_com/tests/test_streams.py::StreamTest::test_one_gib_fast_and_small_memory',
    'toolboxv2/tb_com/tests/test_streams.py::StreamTest::test_hub_killed_breaks_the_stream_loudly',
    'toolboxv2/tb_com/tests/test_streams.py::StreamTest::test_wrong_checksum_is_an_error_on_both_sides',
    'toolboxv2/tb_com/tests/test_settings.py::SettingsTest::test_wrong_values_are_loud',
    'toolboxv2/tb_com/tests/test_security.py::KeyFileTest',
    'toolboxv2/tb_com/tests/test_security.py::LocalBusTest',
    'toolboxv2/tb_com/tests/test_security.py::RightsTest::test_block',
    'toolboxv2/tb_com/tests/test_security.py::PairTest::test_without_invitation_no_entry',
    'toolboxv2/tb_com/tests/test_security.py::PairTest::test_rights_by_manifest',
    'toolboxv2/tb_com/tests/test_tasks.py::StatusTest',
    'toolboxv2/tb_com/tests/test_tasks.py::FailTest',
    'toolboxv2/tb_com/tests/test_tasks.py::CancelTest::test_cancel_while_waiting_never_runs',
    # tb_web P5 (V4): >= 1,3 s gemessen (Kindprozesse, Ausfaelle, Zeitlimits, echter nginx)
    'toolboxv2/tests/test_web/test_ws_push.py::LostReceiverTest',
    'toolboxv2/tests/test_web/test_ws_push.py::ObsMessagesTest',
    'toolboxv2/tb_web/tests/test_runs.py::ControlTest',
    'toolboxv2/tb_web/tests/test_runs.py::KeepTest',
    'toolboxv2/tb_web/tests/test_runs.py::LostWorkerTest',
    'toolboxv2/tb_web/tests/test_runs.py::TriesTest',
    'toolboxv2/tb_web/tests/test_runs.py::ApiTest::test_events_are_live',
    'toolboxv2/tb_web/tests/test_runs.py::ApiTest::test_parallel_limits_one_worker',
    'toolboxv2/tb_web/tests/test_bg.py',
    'toolboxv2/tb_web/tests/test_sse.py::SseTest::test_no_time_limit',
    'toolboxv2/tb_web/tests/test_sse.py::SseTest::test_events_arrive_one_by_one',
    'toolboxv2/tb_web/tests/test_server.py::TimeoutTest',
    'toolboxv2/tb_web/tests/test_server.py::CloseTest',
    'toolboxv2/tb_web/tests/test_server.py::PortRoleTest',
    'toolboxv2/tb_web/tests/test_server.py::HttpTest::test_blocking_handlers_do_not_stop_websockets',
    'toolboxv2/tb_web/tests/test_ws.py::LoadTest',
    'toolboxv2/tb_web/tests/test_access.py::DeviceTrustTest',
    'toolboxv2/tb_web/tests/test_access.py::ClientIpTest',
    'toolboxv2/tb_web/tests/test_settings.py::SettingsTest::test_wrong_values_are_loud',
    'toolboxv2/tb_web/tests/test_fasttb.py::FastTbTest::test_cpu_processes_recover_and_end_with_the_worker',
    'toolboxv2/tb_web/tests/test_isolation.py::IsolationTest::test_full_use_loads_only_tb_modules',
    'toolboxv2/tb_web/tests/test_nginx.py',
    # OODA 5: Waechter B1/B2 (echte Unterprozesse)
    'toolboxv2/tests/test_core/test_testeingang_waechter.py::TestAbbruchOhneWaisen',
    'toolboxv2/tests/test_core/test_testeingang_waechter.py::TestEigeneVenvSammeltEigenenBaum',
    # OODA 4: vom Waechter gemeldet (Gate-Lauf, 4 Kerne)
    'toolboxv2/tests/test_core/test_testeingang.py::TestTbHomePerWorker',
    'toolboxv2/tests/test_core/test_testeingang.py::TestConftestOnlineWinsInTable',
    'toolboxv2/tests/test_core/test_testeingang.py::TestConftestSelection',
    'toolboxv2/tests/test_core/test_testeingang.py::TestSlowWatcher',
    'toolboxv2/tests/test_core/test_testeingang.py::TestTbEntryPoint',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_vfs/test_vfs_pooling.py::TestPollIntegration',
    'toolboxv2/tests/test_mini/test_cloudm/test_cloudm_types.py::TestUserIntegration::test_user_to_user_creator_conversion',
    'toolboxv2/tb_logger/tests/test_engine.py::ShutdownTimeoutTest',
    'toolboxv2/tb_logger/tests/test_engine.py::NonBlockingTest::test_emit_does_not_wait_for_slow_network',
    'toolboxv2/tb_logger/tests/test_send.py::LoudOnceTest::test_outage_one_line_recovery_one_line',
    'toolboxv2/tb_logger/tests/test_send.py::AnswerTest::test_401_loud_once_then_pause',
    # OODA 1: Messung seriell
    'toolboxv2/tests/test_core/test_brodcast/test_bv_server_client.py::TestBrodcast::test_make_known',
    'toolboxv2/tests/test_core/test_brodcast/test_bv_server_client.py::TestBrodcast::test_start_client',
    'toolboxv2/tests/test_core/test_cli_version.py::CliVersionTest::test_version_exits_cleanly',
    'toolboxv2/tests/test_core/test_legacy_env_warning.py::LegacyEnvWarningTest::test_each_set_legacy_env_warns_once_and_is_ignored',
    'toolboxv2/tests/test_core/test_wp3_data_api_strecke.py::TestServerGestoppt::test_gestoppter_server_ist_offline',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestMiniWebAutoFeature::test_F_enable_calls_add_tools',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestMiniWebAutoFeature::test_G_registered_tools_have_tool_func',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestMiniWebAutoFeature::test_H_registered_tools_have_name',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestMiniWebAutoFeature::test_I_registered_tools_have_category',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_agent_fetures.py::TestMiniWebAutoFeature::test_K_disable_calls_remove_tools',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_narrator.py::TestNarratorRobustness::test_mixed_workload_priorities',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_vfs/test_vfs_pooling.py::TestMultiAgentSync::test_a_creates_file_b_sees_it',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_vfs/test_vfs_pooling.py::TestMultiAgentSync::test_a_deletes_b_file_b_sees_deletion',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_vfs/test_vfs_pooling.py::TestMultiAgentSync::test_b_writes_to_a_file_a_reads_new_content',
    'toolboxv2/tests/test_isaa/test_base/test_agent/test_vfs/test_vfs_pooling.py::TestPollIntegration::test_dirty_file_not_removed_on_external_delete',
    'toolboxv2/tests/test_isaa/test_base/test_page/test_compat_v3_e2e.py::TestPageCompatV3E2EImport::test_module_importable',
    'toolboxv2/tests/test_isaa/test_codig/test_base_coder.py::TestCoderAgentBash::test_timeout',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestFireJobWithLiveState::test_live_state_finish_written_on_failure',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestFireJobWithLiveState::test_live_state_finish_written_on_success',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_context_pct_calculation',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_context_pct_capped_at_100',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_context_pct_zero_max',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_multiple_jobs_tracked_independently',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_reader_returns_empty_on_corrupt_json',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_reader_returns_empty_when_file_missing',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_roundtrip_serialization',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_tool_calls_capped_at_max',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_writer_finish_removes_entry',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_writer_start_creates_entry',
    'toolboxv2/tests/test_isaa/test_jobs/test_job_manager.py::TestJobLiveState::test_writer_update_iteration',
    'toolboxv2/tests/test_isaa/test_mcp/test_managers.py::TestPerformanceTracker::test_record_multiple_requests',
    'toolboxv2/tests/test_isaa/test_mcp/test_managers.py::TestPerformanceTracker::test_record_request',
    'toolboxv2/tests/test_isaa/test_mcp/test_managers.py::TestPerformanceTracker::test_set_init_time',
    'toolboxv2/tests/test_isaa/test_mcp/test_managers.py::TestPerformanceTracker::test_to_dict',
    'toolboxv2/tests/test_isaa/test_mcp/test_models.py::TestPerformanceMetrics::test_avg_response_time_with_requests',
    'toolboxv2/tests/test_isaa/test_mcp/test_models.py::TestPerformanceMetrics::test_avg_response_time_zero_requests',
    'toolboxv2/tests/test_isaa/test_mcp/test_models.py::TestPerformanceMetrics::test_cache_hit_rate_calculation',
    'toolboxv2/tests/test_isaa/test_mcp/test_models.py::TestPerformanceMetrics::test_cache_hit_rate_zero',
    'toolboxv2/tests/test_isaa/test_mcp/test_models.py::TestPerformanceMetrics::test_initial_values',
    'toolboxv2/tests/test_isaa/test_mcp/test_models.py::TestPerformanceMetrics::test_record_error',
    'toolboxv2/tests/test_isaa/test_mcp/test_models.py::TestPerformanceMetrics::test_record_request',
    'toolboxv2/tests/test_isaa/test_mcp/test_server.py::TestPerformanceTracking::test_performance_recorded',
    'toolboxv2/tests/test_isaa/test_mem/test_exec_code_timeout_and_advisor_gate.py::TestSyncTimeout::test_sync_infinite_loop_respects_timeout',
    'toolboxv2/tests/test_isaa/test_mem/test_exec_code_timeout_and_advisor_gate.py::TestSyncTimeout::test_sync_sleep_respects_timeout',
    'toolboxv2/tests/test_isaa/test_mem/test_live_harness_path_safety.py::TestLiveSessionColonCrash::test_discord_dm_session_id_no_crash',
    'toolboxv2/tests/test_isaa/test_mem/test_live_harness_path_safety.py::TestLiveSessionColonCrash::test_safe_session_id_still_works',
    'toolboxv2/tests/test_isaa/test_shell_background.py::BackgroundTest::test_returns_at_once_and_notifies',
    'toolboxv2/tests/test_isaa/test_shell_tool.py::TestKillProcess::test_killing_the_harness_grandparent_does_not_kill_the_harness',
    'toolboxv2/tests/test_isaa/test_shell_tool.py::TestNoneCommand::test_user_input_without_command',
    'toolboxv2/tests/test_isaa/test_shell_tool.py::TestResume::test_multi_turn_repl_session',
    'toolboxv2/tests/test_isaa/test_shell_tool.py::TestSessions::test_raw_kill_is_blocked_but_input_is_not',
    'toolboxv2/tests/test_mini/test_extras/test_analyser/test_profiler.py::TestE2EDecoratorFunctionGraph::test_both_graphs_produced',
    'toolboxv2/tests/test_mini/test_extras/test_analyser/test_profiler.py::TestE2EDecoratorFunctionGraph::test_function_graph_file_created',
    'toolboxv2/tests/test_mini/test_extras/test_analyser/test_profiler.py::TestE2EDecoratorImportGraph::test_import_graph_file_created',
    'toolboxv2/tests/test_mini/test_extras/test_analyser/test_profiler.py::TestE2EFunctionGraphDataIntegrity::test_call_chain_integrity',
    'toolboxv2/tests/test_mini/test_extras/test_analyser/test_profiler.py::TestE2EFunctionGraphDataIntegrity::test_no_orphan_edges',
    'toolboxv2/tests/test_mini/test_extras/test_analyser/test_profiler.py::TestE2EFunctionGraphDataIntegrity::test_timing_consistency',
    'toolboxv2/tests/test_mini/test_extras/test_analyser/test_profiler.py::TestE2ENoOpWhenDisabled::test_noop_returns_result',
    'toolboxv2/tests/test_mini/test_extras/test_depmanager.py::TestInstallUninstall::test_cycle_pip',
    'toolboxv2/tests/test_mini/test_extras/test_mkdocs.py::TestDocsSystemLiveWorkflow::test_cross_reference_docs_and_code',
    'toolboxv2/tests/test_mini/test_extras/test_mkdocs.py::TestDocsSystemLiveWorkflow::test_full_documentation_workflow',
    'toolboxv2/tests/test_mini/test_extras/test_mkdocs.py::TestDocsSystemLiveWorkflow::test_incremental_indexing',
    'toolboxv2/tests/test_mini/test_extras/test_mkdocs.py::TestDocsSystemLiveWorkflow::test_multi_language_support',
    'toolboxv2/tests/test_mini/test_extras/test_mkdocs.py::TestDocsSystemLiveWorkflow::test_task_context_generation',
    'toolboxv2/tests/test_mini/test_extras/test_mkdocs.py::TestPerformance::test_cache_effectiveness',
    'toolboxv2/tests/test_mini/test_extras/test_mkdocs.py::TestPerformance::test_inverted_index_lookup_speed',
    'toolboxv2/tests/test_mini/test_system/test_find_highest_zip_version_entry.py::TestFindHighestZipVersionEntry::test_find_highest_zip_version_entry_with_invalid_filepath',
    'toolboxv2/tests/test_mini/test_toolboxv2.py::TestToolboxv2Mods::test_01a_crypt',
})



def _under(path, prefix):
    prefix = prefix.rstrip("/")
    return path == prefix or path.startswith(prefix + "/")


def area_of(relpath, areas=None):
    """Bereich einer repo-relativen Datei; der laengste passende Pfad gewinnt. Sonst None."""
    areas = AREAS if areas is None else areas
    relpath = relpath.replace("\\", "/")
    best, best_len = None, -1
    for area, paths in areas.items():
        for p in paths:
            if _under(relpath, p) and len(p.rstrip("/")) > best_len:
                best, best_len = area, len(p.rstrip("/"))
    return best


def _nodeid_match(nodeid, prefix):
    prefix = prefix.rstrip("/")
    if nodeid == prefix:
        return True
    return nodeid.startswith(prefix + "::") or nodeid.startswith(prefix + "/") \
        or nodeid.startswith(prefix + "[")


def tier_of(nodeid, slow=None, online=None):
    """'online' vor 'slow' vor 'fast'."""
    slow = SLOW if slow is None else slow
    online = ONLINE if online is None else online
    nodeid = nodeid.replace("\\", "/")
    if any(_nodeid_match(nodeid, p) for p in online):
        return "online"
    if any(_nodeid_match(nodeid, p) for p in slow):
        return "slow"
    return "fast"


def _is_excluded(relpath):
    return any(_under(relpath, e) for e in EXCLUDED)


# ---------------------------------------------------------------------------
# TB_HOME je Worker (F3, F7): gilt fuer alle Bereiche. Der Controller (kein
# xdist-Worker) legt je Lauf einen neuen Basisordner an; Worker erben ihn.
# ---------------------------------------------------------------------------

def _isolate_tb_home():
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    base = os.environ.get("TB_TEST_HOME_BASE") if worker else None
    if not base:
        base = tempfile.mkdtemp(prefix="tb_test_run_")
        os.environ["TB_TEST_HOME_BASE"] = base
    wid = worker or "main"
    home = os.path.join(base, wid)
    os.makedirs(home, exist_ok=True)
    os.environ["TB_HOME"] = home
    xdg = os.path.join(base, "_xdg", wid)
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "share"),
                     ("XDG_STATE_HOME", "state"), ("APPDATA", "appdata"), ("LOCALAPPDATA", "local")):
        os.environ[var] = os.path.join(xdg, sub)
    os.environ["TB_TEST_DATA_LOCK"] = "1"


# Schreibschutz (testing_guide Regel 6.3): echte Ordner bestimmen, BEVOR umgebogen wird.
from toolboxv2.tests.schreibschutz import Schreibschutz  # noqa: E402

from pathlib import Path as _Path  # noqa: E402

# Das Checkout dieses Laufs ist der Ordner dieser conftest.py (bei einem Lauf in einem
# fremden Baum, z. B. dem Fake-Baum der Testeingang-Tests, also nicht das echte Repo).
def _hat_worker(argv) -> bool:
    n = "0"
    for i, a in enumerate(argv):
        if a in ("-n", "--numprocesses"):
            n = argv[i + 1] if i + 1 < len(argv) else n
        elif a.startswith("--numprocesses="):
            n = a.partition("=")[2]
        elif a.startswith("-n"):
            n = a[2:]
    return n != "0"


# Nur der Controller vergleicht: vor dem Start und nach dem Ende aller Worker, also ueber alles, was sie tun.
# In den Workern waere es derselbe Vergleich noch einmal, und xdist wertet deren Ergebnis nicht aus.
_SCHREIBSCHUTZ = None if os.environ.get("PYTEST_XDIST_WORKER") else Schreibschutz(
    repo=_Path(__file__).resolve().parent, genau=not _hat_worker(sys.argv))
_isolate_tb_home()

# Kein lokales Embedding-Modell im Testlauf (Config-Schalter, kein Mock). Echt: TB_EMBED_LOCAL=1.
os.environ.setdefault("TB_EMBED_LOCAL", "0")
os.environ.setdefault("TB_EMBED_AUTOINSTALL", "0")


def pytest_addoption(parser):
    g = parser.getgroup("tb", "Testeingang tb --test")
    g.addoption("--tb-areas", default=None,
                help="Bereiche, kommagetrennt (Default: alle ohne eigene venv)")
    g.addoption("--tb-tiers", default="fast,slow", help="Stufen: fast,slow,online (Default fast,slow)")
    g.addoption("--tb-slow-limit", type=float, default=None,
                help="Grenze fast/slow in Sekunden fuer den Waechter (Default 2.0)")


def _split(value):
    return [v.strip() for v in str(value).split(",") if v.strip()]


def _tb_selection(config):
    sel = getattr(config, "_tb_selection", None)
    if sel is None:
        raw = config.getoption("--tb-areas")
        areas = _split(raw) if raw else [a for a in AREAS if a not in OWN_RUN]
        tiers = _split(config.getoption("--tb-tiers"))
        bad = [a for a in areas if a not in AREAS]
        if bad:
            raise pytest.UsageError(
                f"Unbekannter Bereich {', '.join(bad)}. Bereiche: {', '.join(AREAS)}")
        badt = [t for t in tiers if t not in TIERS]
        if badt:
            raise pytest.UsageError(f"Unbekannte Stufe {', '.join(badt)}. Stufen: {', '.join(TIERS)}")
        sel = (frozenset(areas), frozenset(tiers))
        config._tb_selection = sel
    return sel


def _rel(config, path):
    try:
        return os.path.relpath(str(path), str(config.rootpath)).replace("\\", "/")
    except ValueError:  # anderes Laufwerk (Windows)
        return str(path).replace("\\", "/")


def pytest_ignore_collect(collection_path, config):
    rel = _rel(config, collection_path)
    if _is_excluded(rel):
        return True
    if collection_path.is_file() and collection_path.suffix == ".py":
        name = collection_path.name
        if name.startswith("test_") or name.endswith("_test.py"):
            areas, _ = _tb_selection(config)
            if area_of(rel) not in areas:
                return True
    return None


def pytest_collection_modifyitems(config, items):
    areas, tiers = _tb_selection(config)
    keep, drop = [], []
    for item in items:
        rel = _rel(config, item.path)
        area = area_of(rel)
        tier = tier_of(item.nodeid)
        item._tb_tier = tier
        if area not in areas or tier not in tiers:
            drop.append(item)
            continue
        item.add_marker(getattr(pytest.mark, f"area_{area}"))
        if tier != "fast":
            item.add_marker(getattr(pytest.mark, tier))
        keep.append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


_TOO_SLOW = []


def pytest_runtest_logreport(report):
    if report.when != "call":
        return
    limit = _SLOW_LIMIT_RUN[0]
    if report.duration >= limit and tier_of(report.nodeid) == "fast":
        _TOO_SLOW.append((report.nodeid, report.duration))


_SLOW_LIMIT_RUN = [SLOW_LIMIT_S]


def _excluded_in_run(config):
    roots = [str(a).split("::")[0] for a in (config.args or [])] or [str(config.rootpath)]
    roots = [_rel(config, os.path.abspath(r)) for r in roots]
    n = 0
    for e in EXCLUDED:
        if not os.path.exists(os.path.join(str(config.rootpath), e)):
            continue
        if any(r in ("", ".") or _under(e, r) for r in roots):
            n += 1
    return n


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if hasattr(config, "workerinput"):
        return
    tr = terminalreporter
    if _TOO_SLOW:
        tr.write_line("")
        tr.write_line(f"zu langsam für fast: (unmarkiert, >= {_SLOW_LIMIT_RUN[0]:g} s)", yellow=True)
        for nodeid, dur in sorted(_TOO_SLOW, key=lambda x: -x[1]):
            tr.write_line(f"  {dur:6.2f} s  {nodeid}")
    n = _excluded_in_run(config)
    if n:
        tr.write_line(f"ausgeschlossen: {n} {'Datei' if n == 1 else 'Dateien'}")

# ---------------------------------------------------------------------------
# Plugin declarations — MUST be in root conftest, nowhere else
# ---------------------------------------------------------------------------

pytest_plugins = ("pytest_asyncio",)

# ---------------------------------------------------------------------------
# CI / mock detection
# ---------------------------------------------------------------------------

IS_CI = os.getenv("CI", "false").lower() == "true"
FORCE_MOCK = os.getenv("MOCK_EXTERNAL_SERVICES", "false").lower() == "true"
SHOULD_MOCK = IS_CI or FORCE_MOCK


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------


@pytest.hookimpl(trylast=True)                         # erst beendet xdist die Worker
def pytest_sessionfinish(session, exitstatus):
    """Hat ein Test echte Zustandsordner veraendert, scheitert der Lauf (Regel 6.3)."""
    if _SCHREIBSCHUTZ is None:
        return
    text = _SCHREIBSCHUTZ.unterschiede()
    tw = session.config.get_terminal_writer()
    if _SCHREIBSCHUTZ.dauer > 5:                       # sonst sieht es aus, als waeren die Tests langsam
        tw.line()
        tw.line(f"Schreibschutz: {len(_SCHREIBSCHUTZ.vorher)} Eintraege in echten Zustandsordnern, "
                f"{_SCHREIBSCHUTZ.dauer:.0f} s fuer zwei Durchgaenge")
    if text:
        tw.line()                                  # eigene Zeile, nicht hinter der Fortschrittsanzeige
        tw.line(f"SCHREIBSCHUTZ: {text}", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED

def pytest_configure(config):
    """Register all custom markers used across the test suite."""
    _tb_selection(config)  # Bedienfehler frueh melden (Exit 4)
    limit = config.getoption("--tb-slow-limit")
    _SLOW_LIMIT_RUN[0] = SLOW_LIMIT_S if limit is None else limit
    config.addinivalue_line("markers", "slow: Stufe slow (tb --test, Wurzel-conftest)")
    config.addinivalue_line("markers", "online: Stufe online, Live/Betrieb (tb --test, Wurzel-conftest)")
    for _area in AREAS:
        config.addinivalue_line("markers", f"area_{_area}: Bereich {_area} (tb --test)")
    config.addinivalue_line("markers", "requires_minio: mark test as requiring MinIO")
    config.addinivalue_line("markers", "requires_llm: mark test as requiring LLM API")
    config.addinivalue_line("markers", "integration: mark test as integration test")
    config.addinivalue_line("markers", "real_app: mark test as requiring a real App instance")


# ---------------------------------------------------------------------------
# MinIO mock
# ---------------------------------------------------------------------------

class MockMinioClient:
    """In-memory MinIO replacement — no real server needed."""

    def __init__(self, *args, **kwargs):
        self._buckets: Dict[str, Dict[str, bytes]] = {}

    def bucket_exists(self, bucket_name: str) -> bool:
        return bucket_name in self._buckets

    def make_bucket(self, bucket_name: str, *args, **kwargs):
        self._buckets.setdefault(bucket_name, {})

    def put_object(self, bucket_name: str, object_name: str, data, length: int,
                   *args, **kwargs):
        self._buckets.setdefault(bucket_name, {})
        self._buckets[bucket_name][object_name] = (
            data.read() if hasattr(data, "read") else data
        )

    def get_object(self, bucket_name: str, object_name: str, *args, **kwargs):
        if bucket_name in self._buckets and object_name in self._buckets[bucket_name]:
            mock_response = MagicMock()
            mock_response.read.return_value = self._buckets[bucket_name][object_name]
            mock_response.data = self._buckets[bucket_name][object_name]
            return mock_response
        raise Exception(f"Object {object_name} not found in bucket {bucket_name}")

    def remove_object(self, bucket_name: str, object_name: str, *args, **kwargs):
        if bucket_name in self._buckets:
            self._buckets[bucket_name].pop(object_name, None)

    def list_objects(self, bucket_name: str, prefix: str = "", *args, **kwargs):
        if bucket_name not in self._buckets:
            return []
        result = []
        for key, data in self._buckets[bucket_name].items():
            if key.startswith(prefix):
                obj = MagicMock()
                obj.object_name = key
                obj.size = len(data)
                result.append(obj)
        return result

    def fget_object(self, bucket_name: str, object_name: str, file_path: str,
                    *args, **kwargs):
        data = self._buckets.get(bucket_name, {}).get(object_name, b"")
        with open(file_path, "wb") as f:
            f.write(data)

    def fput_object(self, bucket_name: str, object_name: str, file_path: str,
                    *args, **kwargs):
        with open(file_path, "rb") as f:
            self.put_object(bucket_name, object_name, f.read(), 0)


# ---------------------------------------------------------------------------
# LiteLLM / Ollama mocks
# ---------------------------------------------------------------------------

def _mock_llm_response(content: str = "Mock LLM response for testing."):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message = MagicMock()
    response.choices[0].message.content = content
    response.choices[0].message.role = "assistant"
    response.usage = MagicMock(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    response.model = "mock-model"
    response.id = "mock-response-id"
    return response


async def _mock_acompletion(*args, **kwargs):
    return _mock_llm_response()


def _mock_completion(*args, **kwargs):
    return _mock_llm_response()


# ---------------------------------------------------------------------------
# Fixture: auto-mock external services in CI
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_external_services(monkeypatch):
    """Automatically mock MinIO and LiteLLM when running in CI."""
    if not SHOULD_MOCK:
        yield
        return

    monkeypatch.setenv("MOCK_EXTERNAL_SERVICES", "true")

    try:
        monkeypatch.setattr("minio.Minio", MockMinioClient)
    except (ImportError, AttributeError):
        pass

    try:
        import litellm
        monkeypatch.setattr(litellm, "completion", _mock_completion)
        monkeypatch.setattr(litellm, "acompletion", _mock_acompletion)
    except (ImportError, AttributeError):
        pass

    yield
