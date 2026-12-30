# Oberflächen ziehen mit

> Regel 14 im [TB-Weg](README.md): Zieht etwas in `tb_core` um oder wird dort erweitert, gehört die Bedienung zum selben Auftrag.
> Fertig ist es erst, wenn Menschen **und** Agenten es benutzen können und ein Test das zeigt.

## Welche Oberflächen

| Oberfläche | Für wen | Woher sie weiß, was es gibt | Stand |
|---|---|---|---|
| **localUI** (`tb local-ui`) | Menschen, isaa | Quelltext der Mods, `tb --help`, `feature.yaml` | gebaut: [Specs](../../../toolboxv2/tb_core/localUI/specs.md) |
| **localCLI** (Terminal) | Menschen | derselbe Katalog wie localUI | Menü gebaut, Umbau läuft: [Specs](../../../toolboxv2/tb_core/localCLI/specs.md); CLI-Werkzeuge werden über den [cliAdapter](../../../toolboxv2/tb_core/cliAdapter/specs.md) angebunden |
| **MCP-Tool für Agenten** | Agenten | soll dieselbe Quelle nutzen wie localCLI | **offen**, eigener Auftrag nach localCLI |

Nichts davon führt eine eigene Liste. Neues erscheint, weil es richtig angemeldet ist, nicht weil es jemand einträgt.

## Auch von einem anderen Gerät

Was in localUI geht, geht auch auf einem Server ohne Desktop: F5, dann F7 (oder `tb @c0`, dann F7) öffnet dessen localUI im
Browser des eigenen PCs, durch einen SSH-Tunnel. Regeln: [localCLI §4](../../../toolboxv2/tb_core/localCLI/specs.md), Schutz: [localUI §6a](../../../toolboxv2/tb_core/localUI/specs.md).

Dafür muss jede neue Seite:

- relative Adressen benutzen (`/api/…`), nie `localhost:8467`,
- die Prüfung „nur dieser Rechner“ aus `tb_web.access` oder `localUI/local_only.py` nehmen, keine eigene,
- nur `127.0.0.1` öffnen. Ohne Anmeldung kommt nichts ins Netz.

## Was in welchem Schritt dazukommt

| OODA | Zusätzlich |
|---|---|
| 1 Analyse | Welche Funktionen und Befehle ändern sich? Wer benutzt sie in localUI, localCLI, als Agent? |
| 2 Specs | Je Funktion: Name, Eingaben, Ergebnis, braucht sie eine Anmeldung (`level`)? |
| 3 Tests | Ein Test, der die neue Funktion **über die Oberfläche** startet, nicht nur direkt |
| 4 Bauen | Anmelden, starten, ansehen. Alte Einträge verschwinden, gespeicherte Abläufe laufen weiter |
| 5 Betrieb | Im Wheel: `tb local-ui` zeigt und startet sie |

## Checkliste je Funktion

- [ ] Mit `export(mod_name=…)` angemeldet, erste Zeile des Docstrings sagt, was sie tut.
- [ ] Typen an allen Parametern. Daraus entstehen Formular und Prüfung.
- [ ] Liest sie eine Web-Anfrage? Dann `request_as_kwarg=True`. localUI baut die Anfrage selbst; der Absender ist immer die echte Anmeldung.
- [ ] `level=1` oder höher **nur**, wenn wirklich jemand angemeldet sein muss. Ohne Angabe läuft sie lokal auch für Gäste.
- [ ] Sie gibt einen Wert oder ein `Result` zurück. `print` ist kein Ergebnis.
- [ ] Eigene Seite, Meldung oder Frage? Deutsch **und** Englisch (`T(…)`, Regel 15), in beiden Sprachen angesehen.
- [ ] Als Schritt in einem Ablauf ausprobiert.

## Prüfen

```bash
PW_CHROMIUM=<Pfad> tb --test localui --online
```

Die Tests unten starten einen echten Server und einen Browser, deshalb `--online`. `tb --test localui` prüft den Rest.

| Test in `toolboxv2/tests/test_localui/` | Wacht darüber |
|---|---|
| `test_all_functions.py` | Alles, was ein Mod beim Laden anmeldet, steht in der Liste. **Neuer Mod: in `PackageTest.MODS` eintragen** |
| `test_webrequest.py` | Funktionen mit Anfrage laufen ohne Web, niemand gibt sich als jemand anderes aus |
| `test_language.py` | Jeder Text hat beide Sprachen. Prüft ganz `tb_core` und jede Datei, die `T` benutzt, ohne Liste |
| `test_language_ui.py`, `test_setup_page.py` | Kein deutscher Rest auf den echten Seiten, in der CLI, in `/setup` und `/account` |
| `test_cli_tunnel.py` | F7: localUI eines Geräts im eigenen Browser, über echtes `ssh`; nur mit Schlüssel, danach bleibt nichts übrig |
| `test_workshop.py`, `test_focus_flow.py` | Bauen, Starten und Ansehen in der Werkstatt |
