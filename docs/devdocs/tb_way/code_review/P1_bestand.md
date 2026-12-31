# code_review — Phase 1: Bestand

Stand: `07a8eda` · 2026-12-30 · Nur Beobachtung, kein Produktcode geändert. Lesezeit: 3 Minuten.
Phasenplan: **▶ 1 Bestand** · 2 Analyse · 3 Entscheidungen (mit Owner) · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren.
✔ = hier ausgeführt · ◆ = im Code gelesen

**Auftrag:** Ein zweiter Flow neben `auto_git_commit`. Ein Agent in einer Sandbox prüft und testet Änderungen: Spec eingehalten, nichts verloren oder abgewertet, TB-Regeln, unfertige Arbeit, Sicherheit. Er nutzt die Analyse-Tools der ToolBox. Er soll gut **und** schnell sein. Idee zur Diskussion: ein unabhängiger Agent versteckt Fehler, um den Reviewer zu prüfen.

## 1. Was wir schon haben

| Teil | Ort | Nutzen für den Reviewer |
|---|---|---|
| Kopie des Projekts, auch mit offenen Änderungen | `mods/IsaaLoop/source.py` `Workspace` | Dein Checkout wird nur gelesen |
| Sandbox ohne Netz, ohne Rechte, mit Limits und den Paketen, die die ToolBox braucht | `isaa/base/bench/sandbox.py` `DockerBox` | Tests laufen sofort. pytest ist im Image, `ruff`, `radon`, `vulture`, `bandit` fehlen ◆ |
| Sandbox mit Browser und Netz (AIO) | `isaa/base/patch/sandbox_backend.py` | nutzt der isaa loop. Pakete der ToolBox sind nicht enthalten |
| Agent nur mit eigenen Werkzeugen, Zeitlimit, Geduld bei Rate-Limits | `mods/IsaaLoop/agent.py` | gleiche Bauart |
| Testeingang mit 20 Bereichen | `tb --test`, Wurzel-`conftest.py` | aus geänderten Dateien folgt der Bereich |
| Analyse: Komplexität, toter Code, Lint, Sicherheit, Laufzeit | `tb analyze` (`utils/extras/code_analyzer`) | Fakten ohne LLM, siehe §2 |
| Fertige Falschlösungen mit bekannter Ursache | 10 Dateien `isaa/base/bench/tasks/*/wrong/*.patch` | Grundstock, um den Reviewer zu messen |
| Regel „Prüfer ohne Vorwissen“ | isaa loop, specs §17–24 | hat dort über mehrere Runden echte Fehler gefunden |

## 2. `tb analyze` am echten Code gemessen ✔

Nur Produktdateien (`.py`, ohne Tests), alter gegen neuen Stand. „Neu“ = Fund mit gleicher Regel und Zeile gab es vorher nicht.

| Prüfung | `89ed83a`, 42 Dateien: alle → neu | `07a8eda`, 76 Dateien: alle → neu | Dauer (je Stand) |
|---|---|---|---|
| Toter Code | 879 → **13** | 1471 → **199** | 1–2 s |
| Lint | 455 → **4** | 714 → **66** | 1 s |
| Komplexität über 15 | 123 → **3** | 191 → **23** | 4–7 s |
| Sicherheit | 190 → **0** | 343 → **53** | 10–18 s |

| Fund | Folge |
|---|---|
| Nur der **Unterschied** ist brauchbar, das Gesamtbild ist Rauschen | Beide Stände messen, nur Neues zeigen |
| Auch Neues ist oft harmlos: `import subprocess` (B404), „toter“ Code, der nur in einer anderen Datei benutzt wird | Hinweis für den Agent, nie direkt ein Fund |
| **Stiller Ausfall:** Sind `ruff` und `bandit` kaputt, meldet `tb analyze` „0 Funde“ und `errors: []`. Gegenprobe: gleiche Datei, vorher 3 und 2 Funde | Muss vor der Nutzung laut werden (Regel 6) |
| Fehlende Werkzeuge installiert es zur Laufzeit nach | In der Sandbox ohne Netz geht das nicht: ins Image |

## 3. `auto_git_commit`: Fehler, je in einem echten Repo ausgelöst ✔

Handprobe: echter Flow, echtes Git, nur das LLM ersetzt. Unversionierte Dateien bleiben draußen, das ist **gewollt**.

| # | Auslösen | Was passiert | Richtig wäre | Stand |
|---|---|---|---|---|
| F1 | Datei löschen, andere ändern | Nachricht nennt die Löschung, der Commit enthält sie nicht | Löschung im Commit | **behoben** `46ea746` |
| F2 | nur eine Datei löschen | meldet `success: True`, es gibt **keinen** Commit | Commit mit der Löschung | **behoben** `46ea746` |
| F3 | `git rm`, andere ändern | Löschung im Commit, der Agent sieht sie nicht | Agent sieht sie | **behoben** `46ea746` |
| F4 | ein Hook lehnt den Commit ab | meldet `success: True`, der Rückgabewert von `git commit` wird nicht geprüft. Mit `push` läuft danach auch der Push | Fehler melden, nicht pushen | **behoben**: meldet den Fehler, pusht nicht |
| F5 | Dateiname mit Umlaut (`ä b.txt`) | Git liefert den Namen in Anführungszeichen, `git add` scheitert still. Meldet `success: True`, kein Commit | Datei im Commit (`git diff -z`) | offen, meldet jetzt aber einen Fehler statt Erfolg, wenn sonst nichts geändert ist |
| F6 | geänderte Datei schon mit `git add` vorgemerkt, sonst nichts | „No modified files to commit“ | committen | offen |
| F7 | eine Datei vorgemerkt, eine andere nur geändert | beide im Commit, der Agent sieht nur die zweite | beide sehen | offen |
| F8 | Datei wird zum Symlink (Status `T`) | wird übergangen, ohne Hinweis | committen oder melden | offen |

Tests zu F1–F3: `toolboxv2/tests/test_isaa/test_auto_git_commit.py`. Vor dem Fix 5 rot, danach 5 grün, Fix zurückgenommen wieder 5 rot.

**Nebenfund, behoben `c6dd2b9`:** In `tb_core/lang/en.json` fehlte seit `07a8eda` ein Komma. Jeder englische Text stürzte mit `JSONDecodeError` ab.

## 4. Was fehlt

| Lücke |
|---|
| Niemand prüft eine Änderung gegen ihre `specs.md` |
| Kein Abgleich „was gab es vorher“: Funktionen, Routen, Befehle, Tests |
| Kein Maß dafür, ob ein Reviewer gut ist |
| Letzte zwei Commits: 89 Dateien (+1 905 Zeilen) und 200 Dateien (+17 772 Zeilen). Das passt in **keinen** einzelnen Prüfgang |
