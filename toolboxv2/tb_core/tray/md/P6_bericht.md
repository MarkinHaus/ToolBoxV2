# tray — Phase 6 (Bauen): Bericht

Stand: 2026-12-30 · gebaut nach [`specs.md`](specs.md) · Lesezeit: 3 Minuten

**Phasen:** 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs · 5 Tests · **▶ 6 Bauen** · 7 Validieren · 8 Umstellen · 9 Validieren

**Ergebnis:** Der Baustein steht in `tb_core/tray/`. Alle 56 eingefrorenen Tests sind grün, ohne Änderung an ihnen. **Ein alter Test ist rot** (§3).

## 1. Was da ist

| Teil | Stand |
|---|---|
| Tray unter Linux, Windows, macOS | gebaut. macOS lief noch nie |
| `tb tray` mit allen Unterbefehlen, Seite in localCLI | gebaut |
| Start durch CLI, localUI, Daemon, Dienst `tray` | gebaut |
| Schalter `tray.enabled` im Manifest, Standard an | gebaut |
| Tray ↔ App: Anmeldung, Menü, Ereignisse, `tb-worker --tray` | auf unserer Seite gebaut. Die App selbst folgt in Phase 8 |
| Texte deutsch und englisch, Extra `toolboxv2[tray]` | gebaut |

## 2. Prüfungen

| Prüfung | Ergebnis |
|---|---|
| Tests des Trays | 54 grün, dazu 2 mit echter Xfce-Leiste und mit Windows-Python in Wine |
| `tb --test desktop` | 87 grün, 1 rot (§3) |
| Nachbarn: localUI, Kern, CLI | 7 rot und 28 Fehler, **mit und ohne** diesen Umbau dieselben. Die Seitentests von localUI (Teil der 28) liefen hier also nicht |
| Sprache, Importregel | grün, keine neue Altlast |
| Verbrauch im Leerlauf (Linux) | **19,0 MB, 0,025 % CPU**. Grenze: 35 MB, 0,3 % |
| Von Hand: „Beenden“ über localUI | Dienst, Auftrag und localUI selbst weg nach 16 s |
| Von Hand: Start als verpackter Sidecar | Icon läuft. Nachgestellt mit einem Skript namens `tb-worker`, nicht mit einem echten Paket |

## 3. Der rote Test

| | |
|---|---|
| Welcher | `tests/gui_tray/test_tauri_cli_and_onboarding.py::test_daemon_setzt_tb_tray_url_vor_tray_start` |
| Warum | Er sucht in `__main__.py` die Zeile, die das **alte** Tray im Daemon startet. Die entfällt nach specs §8 |
| Fehler in P5 | Der Bericht nannte für diese Datei nur „Importpfad“. Darum habe ich den Test nicht angefasst |
| Vorschlag | Er prüft künftig, dass `TB_TRAY_URL` vor `tray.ensure()` gesetzt ist |

## 4. Anders als im Entwurf

| Fund | Lösung |
|---|---|
| „Beenden“ über localUI beendet den Prozess, der gerade aufräumt | ein losgelöster Prozess räumt auf |
| Verpackt gibt es kein `python -m` | der Sidecar startet sich selbst mit `--tray` und `--tb-tray` |
| Datenordner gelöscht: das Icon blieb für immer | es schließt sich |
| Die Suche nach der App zog Altbestand in `tb_core` | der Ort steht jetzt in `desktop_app.py`, `tb gui` fragt dort nach |

Für die ersten drei gibt es noch **keinen** Test im Repo, nur die Handprobe.

## 5. Bis Phase 8 offen

| Punkt | Folge bis dahin |
|---|---|
| Altes Tray (`fallback_tray.py`) ist noch da, `tb -init web` startet es noch | dort sind zwei Icons möglich |
| Tray der Tauri-App | mit offener App zwei Icons |
| Auswahl im Installer, Schalter in den Einstellungen | es gibt nur `tb tray autostart on\|off` und das Manifest |
| `daemon` beendet sich nach zwei Sekunden selbst (F18) | nicht angefasst, dafür fehlt der Auftrag |
