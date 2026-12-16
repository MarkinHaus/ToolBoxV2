# Testen im TB-Weg: `tb --test`

> Konvention, vom Owner entschieden (E1–E15 in [`OODA1_analyse.md`](OODA1_analyse.md), E16–E19 in [`specs.md`](specs.md)).
> **Stand: Ziel.** `tb --test` kann das erst nach OODA 4. Bis dahin gelten die Befehle in §5.

## 1. Eine Anlaufstelle

`tb --test` ist der einzige Testeingang: für Menschen, Agenten und CI. Kein Agent baut sich einen eigenen pytest-Befehl. Fehlt etwas, wird `tb --test` erweitert.

```
tb --test [bereich …] [--fast|--slow|--online] [-- pytest-optionen]
```

| Beispiel | Wirkung |
|---|---|
| `tb --test` | alle Bereiche, fast + slow |
| `tb --test manifest tb_logger` | nur diese zwei Bereiche, fast + slow |
| `tb --test core --fast` | nur die fast-Tests von `core` |
| `tb --test --online` | nur die online-Tests aller Bereiche |
| `tb --test manifest -- -x -k loader` | alles nach `--` geht unverändert an pytest |

## 2. Stufen

| Stufe | Was | Läuft im Default? |
|---|---|---|
| **fast** | unter 2 s je Test, ohne Netz und ohne externe Programme | ja |
| **slow** | ab 2 s je Test (Stress, große Datenmengen, echte Subprozesse) | ja |
| **online** | Live- und Betriebstests (`testing_guide.md` Regel 9): echter Server-Start, Browser, Docker, MinIO, echtes LLM, Netz | nein, nur auf Anfrage |

- Die Grenze fast/slow liegt bei **2 s**. Ein Wächter meldet unmarkierte Tests, die länger brauchen.
- Ein Test ohne Eintrag gilt als fast.

## 3. Bereiche (Namespace)

- Bereich und Stufe stehen als **Namespace in der Wurzel-`conftest.py`** (sie sieht alle Testorte): eine Tabelle Bereich → Pfade + einzelne Dateien, dazu die slow- und online-Einträge.
- Bereiche: `core`, `mini`, `web`, `isaa`, `clis`, `exotic`, `manifest`, `tb_logger`, `container`, `isaa_ui`, `videoflow`, `desktop`, `repo`, `registry`, `llm_gateway`. `com` kommt mit tb_com dazu.
- `registry` und `llm_gateway` laufen in ihrer eigenen venv. Fehlt der Checkout oder die venv, meldet `tb --test` das und überspringt nur diesen Bereich.
- Die Testdateien bleiben reines unittest, ohne pytest-Marker im Testcode.
- Ein Bereich ist mehr als ein Ordner. Beispiel `manifest`: `tb_manifest/tests` plus die zugehörigen Dateien in `toolboxv2/tests`.
- Default: **alle Bereiche**.

## 4. Ausführung

- **Parallel** mit eigenem `TB_HOME` je Worker.
- **Live-Ausgabe im Terminal:** Jede Zeile von pytest erscheint sofort. Nichts wird gepuffert oder verschluckt.
- Das Ergebnis zählt gegen die Baseline: dieselbe Auswahl, derselbe Befehl → „neu rot: 0“.

## 5. Bis zur Umsetzung (heute gültig)

| Zweck | Befehl |
|---|---|
| Hauptsuite wie CI | `MOCK_EXTERNAL_SERVICES=true IS_OFFLINE_DB=true python -m pytest toolboxv2/tests/ -m "not icli2_betrieb"` |
| Ein Baustein | Befehle in `tb_way/<baustein>/02_entwickeln.md` (z. B. `python -m unittest discover -s toolboxv2/tb_manifest/tests -t .`) |
