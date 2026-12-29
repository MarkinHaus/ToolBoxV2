# OODA 15: Widgets im Standard-Design

Patch: `patches/OODA15_isaa_widget_design.patch`. Er baut auf OODA 9 bis 14 auf.

## 1. Ursachen

| Befund | Ursache |
|---|---|
| Schrift 9 und 11 px, blasse Titel | Die Isaa-UI lädt den tbjs-Stil nicht (`inject_style = False`). Im Dunkeln galten überall die Notwerte |
| HTML-Widgets: weiß auf weiß im Dunkeln, weiß auf hell im Hellen | feste weiße Schrift im Rahmen, der Rahmen kannte das Thema nicht |
| Diagramme dunkelgrau und rechts abgeschnitten | festes Vega-Thema `dark`, Breite samt Innenabstand gemessen |
| Karten klebten aneinander | `height: 100%` überschrieb den Abstand des Rasters |

## 2. Lösung

- **Ein Standard:** `static/widget.css` mit den Werten und Elementen aus `tb_core/localUI/static/app.css` und tbjs, Schrift IBM Plex. Ein Test vergleicht die Werte mit der Local-UI.
- **Er gilt überall:** Karte, Markdown, Tabelle, Formular, Code, Diagramm, Controller und in HTML-Widgets. Ein Themenwechsel wirkt sofort.
- **Eigenes gewinnt:** Stile eines Widgets gehen vor. Eine Seite (`htmldoc`), die sich selbst gestaltet, bleibt unverändert auf Weiß.
- **Höhe:** Neue Widgets ohne feste Größe werden so hoch wie ihr Inhalt, höchstens 8 Zeilen. Gespeicherte und angeheftete Größen bleiben.
- **Controller, „Active“:** zeigt den Namen aus der Kopfzeile, die Art klein daneben. Beim Zeigen auf eine Zeile wird die Karte umrandet.
- **Handy:** Der Aktivitäts-Knopf verdeckt das „×“ der ersten Karte nicht mehr.
- **Der Agent weiß es:** `define_template` nennt die fertigen Elemente und Farben.
- **Diagrammfarben:** eigene geprüfte Reihe. Die Zustandsfarben der Local-UI sind bei Rot-Grün-Schwäche nicht zu unterscheiden.

## 3. Prüfung

| Prüfung | Ergebnis |
|---|---|
| Alle Texte in 8 Widgets und Controller, dunkel, hell, Handy | kleinste Schrift 13 px (vorher 9), Kontrast überall mindestens 4,5:1 |
| Verhalten im Browser | 23 von 23 |
| Gegenproben: 7 eingebaute Fehler | alle rot. Einer blieb zuerst grün, die Prüfung dafür ist ergänzt |
| `test_isaa_ui` und die Tests in `mods/isaa/ui/tests` | grün |

## 4. Gemeldet, nicht geändert

- Ein Häkchen-Feld im Formular schickt immer denselben Wert, egal ob es angehakt ist. Die Beschreibung für den Agenten nennt diese Feldart nicht.
- Das Markdown-Widget setzt HTML aus dem Text ungefiltert ein.
- Alte Vorlagen mit fest eingetragener weißer Schrift bleiben im hellen Thema schlecht lesbar.
- Der Rest der Isaa-UI (Chat, Seitenleiste, Aktivität) nutzt weiter die Notwerte und die Systemschrift.
