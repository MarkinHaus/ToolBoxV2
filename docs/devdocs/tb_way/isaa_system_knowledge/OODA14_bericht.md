# OODA 14: Eigene Web-Apps in der laufenden Oberfläche (Systemwissen, Teil 2)

Patch: `patches/OODA14_isaa_apps.patch`. Er baut auf OODA 9 bis 13 auf. Vorgaben: `specs.md` §6.

## 1. Ablauf

1. Der Agent legt mit `create_app` eine kleine lauffähige App in `TB_HOME/apps/<name>/` an und ändert sie.
2. `publish_app` lädt sie in einem eigenen Prozess und ruft jede GET-Seite ohne Pflichtangaben auf (Beispiel-App: 0,4 s).
3. Ist alles in Ordnung, hängt sie ohne Neustart unter `/apps/<name>/` in der offenen Oberfläche. Der Agent gibt nur den Link weiter.

| Punkt | Umsetzung |
|---|---|
| Fehler | kommen mit Datei und Zeile zurück, auch Adressen, die aus der App herausführen |
| Neue Fassung | gleicher Link, Wechsel in einem Schritt. Eine kaputte ersetzt die laufende nie |
| Neustart | Veröffentlichte Apps kommen nach der Prüfung wieder, eine kaputte wird übersprungen und angezeigt |
| Zugriff | nur vom eigenen Rechner, auch bei WebSockets und trotz `auth=False` |
| Anzeige | Seitenleiste „Apps“: öffnen, neu laden, veröffentlichen, entfernen. Entfernen löscht keine Dateien |
| Terminal | Ein Agent in einem anderen Prozess veröffentlicht in die laufende Oberfläche. Läuft keine, erscheint die App beim nächsten Start |
| Schalter | Werkzeuge und Leitfaden hängen am Schalter `system_knowledge`. Sub-Agents können nichts veröffentlichen |

Der Kern liegt in `tb_core/localUI/own_apps.py` und gilt für `tb local-ui` und die Isaa-UI. Neues Manifest-Feld: `paths.apps_dir` (Vorgabe `./apps`).

Nebenbei: Links in Antworten öffnen jetzt einen neuen Tab, statt den Chat zu ersetzen.

## 2. Grenzen

- Eine App läuft im Prozess der Oberfläche mit deren Rechten. Die Prüfung findet Fehler, sie schützt nicht vor schädlichem Code.
- Die Prüfung ruft GET-Seiten wirklich auf. Eine Seite, die beim Anzeigen etwas ändert, tut das auch dabei.
- `@app.service` und `@app.background` einer entfernten App bleiben bis zum Neustart der Oberfläche angemeldet.
- `app.run_cpu` geht nur mit Funktionen aus einem Mod, nicht aus dem App-Ordner.

## 3. Prüfung

| Prüfung | Ergebnis |
|---|---|
| Echter Server, echter Prüfprozess: einhängen, ersetzen, Anfragen während des Wechsels, Neustart, anderer Prozess, Zugriff aus dem Netz | 12 Tests grün |
| Der Weg vom ersten Wort bis zum Link mit den Werkzeugen und dem Code aus dem Leitfaden | grün |
| Browser gegen die echte Isaa-UI: veröffentlichen, öffnen, Fehler, entfernen, Handy | 11 von 11 |
| Browser-Tests `test_isaa_ui`, `test_language_ui` | 11 von 11 |
| Gegenproben: 8 eingebaute Fehler | alle 8 rot. Einer blieb zuerst grün, der Test dafür ist ergänzt |
| Übrige localUI-Tests mit und ohne Patch | dieselben Ergebnisse, neu rot: 0 |

Schon vorher rot: `test_docker_build::test_all_feature_build_args_declared`. Zwei Terminal-Tests in `test_language_ui` hängen an der Zeit: unter voller Last rot, mit und ohne Patch, einzeln grün.

Gemeldet, nicht geändert: Ohne die gebaute Datei `tb_web/tbjs/dist/tbjs.css` startet kein FastTB-Server. Sie fehlt in einem frischen Checkout, bis das Frontend gebaut ist.
