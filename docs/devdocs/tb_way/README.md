# Der TB-Weg: wie Sachen in der ToolBox gemacht werden

> Für Menschen. Lebendes Dokument: Jeder abgeschlossene Baustein ergänzt §5 und, wenn er etwas Neues gelernt hat, §3.
> Für Agenten gibt es die Kurzfassung [`AGENTS.md`](AGENTS.md).
> Erstes Beispiel dieses Wegs: `tb_manifest` (Dezember 2026), 5 OODA-Schritte, je mit Freigabe durch den Owner.

## 1. Die Idee in drei Sätzen

Wir bauen in kleinen, **freigegebenen** Schritten. Erst wird verstanden und festgeschrieben, dann geprüft, dann gebaut. Kein Schritt beginnt, bevor der vorige vom Owner freigegeben ist. Und was nicht im echten Betrieb gelaufen ist, gilt nicht als erledigt.

## 2. Der Ablauf: OODA 1–5

| Schritt | Was passiert | Ergebnis (liegt im Paketordner) | Gate |
|---|---|---|---|
| **1 Analyse** | Ist-Zustand lesen: alle Aufrufer, Pfade, Envs, Brüche. Fragen an den Owner sammeln | `OODA1_analyse.md` | Owner beantwortet die Fragen |
| **2 Specs** | Entscheidungen (E1, E2 …), API, Verhalten, Fehlertypen festschreiben | `specs.md` = **Source of Truth** | „Specs freigeben“ |
| **3 Tests** | Tests schreiben, die genau die Specs prüfen. Sie sind rot, solange Code fehlt | `tests/` | „Tests freigeben“ → **eingefroren** |
| **4 Bauen** | Implementieren, bis die eingefrorenen Tests grün sind. Aufrufer umstellen, Altes löschen | Code + `OODA4_bericht.md` | „OODA 4 freigeben“ |
| **5 Betrieb** | Wheel, Installer, Desktop (Tauri), Docker, Bestandsnutzer: echt ausführen | `OODA5_bericht.md` | „OODA 5 freigeben“ |

Nach **jedem** Schritt bekommt der Owner eine anwendbare `.patch`-Datei (`patches/OODA<n>_*.patch`). Er wendet sie an und liest den Code selbst. Der Patch wird vorher in einem sauberen Worktree geprüft: Er lässt sich anwenden, der Baum ist identisch mit dem Commit, und die Tests laufen.

## 3. Regeln, die sich bewährt haben

1. **Lesbar in 2–6 Minuten.** Specs, Berichte und READMEs sind kurz und auf den Punkt. Tabellen statt Prosa. Keine Ausschweifungen.
2. **Eine Source of Truth.** `specs.md` entscheidet. Weicht der Code ab, ist der Code falsch, oder die Spec wird mit Freigabe geändert.
3. **Tests sind ab OODA 3 eingefroren.** Sie führen die Implementierung, nicht umgekehrt. Ändern nur mit ausdrücklichem OK des Owners. Ideen aus bestehenden Tests werden übernommen, ihr Code wird nicht abgeschrieben.
4. **Fragen statt raten.** Bei Unklarheit fragt der Agent, mit Optionen und einer Empfehlung. Die Antworten werden zu Entscheidungen (E-Nummern) und stehen in den Specs.
5. **Keine Abkürzungen.** An jedem Zwischenpunkt wird geprüft. Jede Prüfung bekommt eine **Gegenprobe**: Code kaputt machen → Test muss rot werden.
6. **Fehler sind laut.** Kein `except Exception: pass`. Eigene Fehlertypen, Meldung auf stderr, dann ein definierter Rückfall.
7. **Eine Regel, ein Ort.** Beispiel: Alle Pfade kommen aus `tb_manifest.paths`. Es gibt nur noch eine Pfad-Env, `TB_HOME`. Alte Envs werden nicht still übernommen, sondern lösen eine Warnung aus.
8. **Pakete wie isaa.** Ein Baustein bekommt einen eigenen Ordner mit `pyproject.toml`, ist uv-Workspace-Member und liegt im toolboxv2-Wheel. Abhängigkeiten zeigen nur nach innen.
9. **Ehrlich berichten.** Was nicht lief, steht als „blockiert“ mit Grund im Bericht. Alte Fehler, die man unterwegs findet, werden gemeldet und nur behoben, wenn sie im eigenen Bereich liegen.
10. **Bestandsnutzer zählen.** Vor dem Abschluss läuft der Altzustand (alte `.env`, altes Profil, alte Volumes) gegen den neuen Code.
11. **Prozesszustand isolieren.** Tests eines Bausteins, den die App beim Start mitstartet (z. B. `tb_logger`), laufen in einem eigenen pytest-Prozess. Sonst wirkt der Zustand aus anderen Tests hinein. (tb_logger, D1)
12. **Echte Umgebung schlägt Annahmen.** Docker mit Nicht-root-User und root-eigenem Mount, `python -I`, eigenes `HOME`: So fand OODA 5 von tb_logger zwei Crashes und eine zu offene `.env`.
13. **Ein Testeingang.** Getestet wird über `tb --test`: Bereiche als Namespace in `conftest.py`, Stufen fast (< 2 s) / slow / online (Live, Betrieb), Default fast + slow, parallel mit Live-Ausgabe. Details: [`testen/konvention.md`](testen/konvention.md) *(umgesetzt in OODA 4: [Specs](testen/specs.md), [OODA 4](testen/OODA4_bericht.md), [OODA 5](testen/OODA5_bericht.md), abgeschlossen)*.
14. **Oberflächen ziehen mit.** Was in `tb_core` umzieht oder dort erweitert wird, ist erst fertig, wenn es in localUI, localCLI und (sobald gebaut) als MCP-Tool für Agenten benutzbar und dort getestet ist. Details und Checkliste: [`oberflaechen.md`](oberflaechen.md).
15. **Zwei Sprachen, immer.** Jeder Text, den ein Mensch sieht, gibt es auf Deutsch und Englisch: Web, CLI, Einrichtung, Installer-Fenster, neue Mods. Er entsteht mit beiden Fassungen im selben Commit; `app.language` im Manifest entscheidet. Code-Kommentare und Logs bleiben englisch. Anleitung: [`lang/README.md`](../../../toolboxv2/tb_core/lang/README.md). Wächter: `test_language.py`.
16. **Bausteine stehen unten.** Kein `tb_*` importiert aus `utils`, `toolbox`, `mods` oder `flows`, auch nicht lazy in einer Funktion und nicht über `from toolboxv2 import get_app`. Was ein Baustein von dort braucht, zieht in einen Baustein um. `tb_core` hat noch eine Restliste, sie darf nur kürzer werden. Wächter: `test_tb_import_rule.py`.

## 4. Rollen

| Owner | Agent |
|---|---|
| beantwortet Fragen, gibt jeden Schritt frei | analysiert, schreibt Specs, Tests, Code und Berichte |
| liest Patch + Bericht | prüft jeden Patch im sauberen Worktree, committet, pusht |
| entscheidet über Scope-Erweiterungen | meldet Funde, statt den Scope still zu erweitern |

## 5. Bausteine, die so gebaut wurden

| Baustein | Zweck | Doku |
|---|---|---|
| `tb_manifest` | `TB_HOME`, alle Zustandspfade, Manifest laden/speichern, Instanzen, Converter | [Aufbau](tb_manifest/01_aufbau.md) · [Entwickeln & Testen](tb_manifest/02_entwickeln.md) · [Verwendung](tb_manifest/03_verwendung.md) |
| `tb_logger` | System- und Audit-Log in `TB_HOME/logs`, Anonymisierung, Senden an OpenObserve, `tb logs` | [Aufbau](tb_logger/01_aufbau.md) · [Entwickeln & Testen](tb_logger/02_entwickeln.md) · [Verwendung](tb_logger/03_verwendung.md) |
| `tb_com` | Nachrichten, große Daten und Aufgaben zwischen TB-Prozessen, auch auf anderen Rechnern; `tb com` | [Specs](../../../toolboxv2/tb_com/md/specs.md) · [Verwendung](../../../toolboxv2/tb_com/README.MD) |
| `isaa bench` | Agenten lösen echte Entwicklungsschritte in einer Sandbox, ein Grader ohne LLM prüft den Endzustand; Web-UI | [Specs](isaa_bench/v2/specs.md) · [Aufbau](isaa_bench/v2/OODA4_bericht.md) · [Bedienung](../../../toolboxv2/mods/isaa/base/bench/Readme.md) |
| `localUI` | Lokale Oberfläche: Übersicht, CLI-Studio, Werkstatt für Abläufe und Mods | [Specs](../../../toolboxv2/tb_core/localUI/specs.md) · [Aufbau](../../../toolboxv2/tb_core/localUI/OODA1c_shell.md) · [Oberflächen-Regel](oberflaechen.md) |

**Neuer Baustein?** Lege `tb_way/<baustein>/` mit denselben drei Dateien an, trage ihn in diese Tabelle und in `AGENTS.md` ein und ergänze §3, wenn eine neue Regel entstanden ist.

**Start-Prompts für die nächsten Bausteine:** [tb_logger](prompts/tb_logger_start.md) · [tb_com](prompts/tb_com_start.md) · [tb_com Phase 7 (Validierung mit isaa)](prompts/tb_com_phase7_validierung.md) · [tb_data Phase 5 (Tests)](prompts/tb_data_phase5_tests.md) · [tb_data Phase 6 (Implementierung)](prompts/tb_data_phase6_impl.md) · [tb_data Phase 9 (Umstellung)](prompts/tb_data_phase9_umstellung.md). Sie werden in eine neue Session kopiert.

**tb_core:** [OODA 1 Analyse](../../../toolboxv2/tb_core/OODA1_analyse.md) (wartet auf Antworten) · [Bereitschaft und Vorschlag für den Schnitt](tb_core/00_bereitschaft.md) · **utils-Umzug:** [Bestand aller utils und CLIs](utils_umzug/P1_bestand.md) · [Entscheidungen und Auswahl Paket B](utils_umzug/P3_entscheidungen.md) · [Bericht](utils_umzug/P5-9_bericht.md)

**CloudM-Umbau:** vorgemerkte Aufgaben aus tb_data (C1–C6, dazu Messwerte) in [`tb_data/specs.md` §19.3](../../../toolboxv2/tb_data/specs.md)

## 6. Siehe auch

- [`testen/konvention.md`](testen/konvention.md): wie Tests ausgeführt werden (`tb --test`)
- [`testing_guide.md`](../testing_guide.md): wie Tests aussehen müssen (Regeln 1–13)
- [`agent_arbeitsprotokoll.md`](../agent_arbeitsprotokoll.md): Ablauf je Einzeländerung (Hypothese, roter Test, Gegenprobe, Gate)
