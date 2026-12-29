# TB-Weg — Agent-Kurzfassung

Langfassung für Menschen: [`README.md`](README.md). Bei Widerspruch gilt die `specs.md` des Bausteins.

## Ablauf (Gate = Owner-Freigabe, nie überspringen)

1. **Analyse** → `OODA1_analyse.md` + Fragen an den Owner
2. **Specs** → `specs.md` (Source of Truth, Entscheidungen E1…)
3. **Tests** → `tests/` im Paketordner; nach Freigabe **eingefroren**, ändern nur mit ausdrücklichem OK
4. **Bauen** → Tests grün, Aufrufer umstellen, Altes löschen → `OODA4_bericht.md`
5. **Betrieb** → Wheel, Installer, Tauri, Docker, Bestandsnutzer echt ausführen → `OODA5_bericht.md`

Nach jedem Schritt: `patches/OODA<n>_*.patch` = `git diff --binary <vorheriger Stand> HEAD`. Im sauberen Worktree prüfen: `git apply --check`, der Baum ist identisch mit HEAD, die Tests laufen. Dann committen, pushen und Patch + Bericht übergeben.

## Pflichten

- Jeder Text muss in 2–6 Minuten lesbar sein: Tabellen, keine Prosa.
- Bei Unklarheit fragen, mit Optionen und Empfehlung. Nicht raten.
- Zu jeder Prüfung gehört eine Gegenprobe (Code brechen → Test rot).
- Fehler laut machen: kein `except Exception: pass`.
- Pfade nur über `tb_manifest`. Einzige Pfad-Env ist `TB_HOME`.
- Neue Tests außerhalb eines eingefrorenen Ordners schreiben.
- Funde außerhalb des Auftrags melden, nicht still beheben.
- Der Bericht nennt „blockiert“ mit Grund.
- Vergleich immer gegen die Baseline: dieselbe Suite, derselbe Befehl, Ergebnis „neu rot: 0“.
- Tests nur über `tb --test` ausführen: Default fast + slow, online (Live/Betrieb) nur auf Anfrage, Grenze fast/slow 2 s. Bereich wählen: `tb --test manifest`; pytest-Optionen nach `--`. Details: [`testen/konvention.md`](testen/konvention.md).
- Während eines Testlaufs nicht committen: Der Schreibschutz prüft den Checkout.
- Umbau nach `tb_core` oder Erweiterung dort: localUI und localCLI (später auch das MCP-Tool) im selben Auftrag nachziehen und über die Oberfläche testen. Checkliste: [`oberflaechen.md`](oberflaechen.md).
- **Zwei Sprachen, immer (Regel 15):** Kein sichtbarer Text ohne `T(…)` und ohne englische Fassung in `tb_core/lang/en.json`, im selben Commit. Gilt für jede neue oder geänderte Oberfläche, auch in Mods. Eine Seite, die ohne Server läuft, trägt ihre Texte selbst (Vorbild `web/installer/index.html`). Anleitung: [`lang/README.md`](../../../toolboxv2/tb_core/lang/README.md).
- **Kein `tb_*` importiert aus `utils`, `toolbox`, `mods`, `flows` (Regel 16)**, auch nicht lazy. Wächter: `tests/test_core/test_tb_import_rule.py`.
- Tests eines Bausteins, den die App mitstartet, im eigenen pytest-Prozess ausführen.

## Bausteine

| Baustein | Lesen vor dem Ändern |
|---|---|
| `tb_manifest` | [Aufbau](tb_manifest/01_aufbau.md) → [Entwickeln & Testen](tb_manifest/02_entwickeln.md) → [Verwendung + Lebenszyklus](tb_manifest/03_verwendung.md) |
| `tb_logger` | [Aufbau](tb_logger/01_aufbau.md) → [Entwickeln & Testen](tb_logger/02_entwickeln.md) → [Verwendung + Lebenszyklus](tb_logger/03_verwendung.md) |
| `isaa bench` | [Specs](isaa_bench/specs.md) → [Aufbau](isaa_bench/OODA4_bericht.md) → [Betrieb](isaa_bench/OODA5_bericht.md) · v2 in Arbeit: [Analyse](isaa_bench/v2/OODA1_analyse.md) → [Specs](isaa_bench/v2/specs.md) |
| `localUI` | [Specs](../../../toolboxv2/tb_core/localUI/specs.md) → [Aufbau](../../../toolboxv2/tb_core/localUI/OODA1c_shell.md) → [Oberflächen-Regel](oberflaechen.md) |

## Weitere Regeln

- [`../testing_guide.md`](../testing_guide.md): Testregeln 1–13
- [`../agent_arbeitsprotokoll.md`](../agent_arbeitsprotokoll.md): Ablauf je Einzeländerung
