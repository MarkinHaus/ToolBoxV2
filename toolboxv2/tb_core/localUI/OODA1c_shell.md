# localUI als Steuerzentrale (Port 8467)

Stand: 2026-12-27. Ergänzt [`specs.md`](specs.md). Wo sich beide widersprechen, gilt diese Datei.

## Richtung

localUI ist kein Chat, kein zweites Obsidian und keine Aufgabenliste. Sie startet Apps, führt CLI-Befehle aus,
nimmt einen Gedanken auf und zeigt eine Aufgabe. Chat und Sprache liegen in der isaa-UI.

| Reiter | Inhalt | Quelle der Daten |
|---|---|---|
| Übersicht | Impuls in den Vault, eine Aufgabe, Apps, Dienste | Markdown im Vault-Ordner, `feature.yaml`, `app.list_mounted()`, Service-Registry |
| CLI-Studio | jeder `tb`-Befehl als Formular | `argparse`-Parser der CLI zur Laufzeit (`cli_probe.py`), Exporte der Mods |
| Werkstatt | Abläufe, Bausteine, Zeitpläne | wie bisher, `specs.md` |
| Einstellungen | Vault-Ordner, Stil, Profil, Konto, Features | Manifest, `onboarding_state()`, Sitzung |

CLI-Studio und Werkstatt erscheinen erst mit den Profi-Werkzeugen. Nichts davon ist im Code aufgezählt:
Kommt ein Befehl oder eine App dazu, steht sie nach dem Neuladen da.

## Regeln

1. **Befehle laufen als Argument-Liste**, nie über eine Shell. Unbekannte Felder und fehlende Pflichtfelder werden vorher abgelehnt.
2. **Admin-Rechte** brauchen `user` und die Löschbefehle. Admin ist, wessen Sitzung Level -1 hat oder wem das verknüpfte Gerät gehört.
   Löschen verlangt zusätzlich die abgetippte Bestätigung. Beides prüft der Server, nicht nur die Oberfläche.
3. **Der Vault-Ordner** steht im Manifest (`paths.vault_dir`). isaa hängt denselben Ordner beschreibbar unter `/vault` ein.
4. **Kompass**: offene Kästchen `- [ ]`. North Star = P0/P1, `#northstar` oder eine Datei mit Roadmap/Ziele im Namen;
   10-Min-Win = `#quick` oder „10 min“; Blocker = passende Wörter plus echte Störungen der ToolBox. Immer genau eine Karte.
5. **isaa aus** heißt: Nur der Schalter nennt es noch.
6. **Anmelden wird nur angeboten**, wenn die gebaute Anmeldeseite da ist.
7. Eigene Dateien liegen unter `/localui`, denn `/static` teilen sich die eingehängten Apps.
8. **Bausteine** kommen aus dem Quelltext aller Mods, in jeder Schreibweise, die die ToolBox kennt: `export(...)`, vorbereitete
   Decorators und `self.tools`. Was sich nicht als Schritt starten lässt, bleibt sichtbar und nennt den Grund.

## Module

`app.py` Routen · `hub.py` Übersicht und Einstellungen · `vault.py` Notizen · `commands.py` und `cli_probe.py` CLI ·
`service.py`, `runner.py`, `store.py` Läufe und Zustand · `outbox.py` bündelt Ausgaben, damit viele Zeilen die Seite nicht blockieren · `functions.py` neue Funktionen in eigenen Mods · `focus.py` Auswahl der Aufgabe des Tages als Ablauf (Schritte in `mods/DayFocus.py`) · `webrequest.py` Anfragen für Funktionen, die eine brauchen · `static/`: `shell.js` Rahmen, `overview.js`, `studio.js`, `workshop.js` Werkstatt, `grid.js` Schritte, `code.js` Quelltext, `settings.js`.

## Tests

`tb_core/localUI/tests/` (eingefroren) und `tests/test_localui/`.

`tests/test_browser.py` ist trotzdem geändert, weil es die Ansichten „Einfach“ und „Profi“ nicht mehr gibt: Die Wege führen
über die Reiter, „isaa aus“ prüft jetzt alle Reiter, Lesbarkeit und Breite auch. Entfallen sind zwei Prüfungen: Umschalten der
Ansicht unter 100 ms und das Merken der Ansicht nach dem Umschalten.
