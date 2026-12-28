# Sprache von Web-Oberfläche und CLI

> Regel 15 im [TB-Weg](../../../docs/devdocs/tb_way/README.md): Jeder sichtbare Text entsteht auf Deutsch und Englisch, im selben Commit.

Manifest: `app.language` = `de` (Vorgabe) oder `en`. Eine Änderung gilt sofort, die Seite im Browser lädt dafür neu.

| Weg | |
|---|---|
| Web | Einstellungen › Sprache |
| Terminal | `tb manifest set app.language en` oder F8 › manifest › app |
| Erster Start | Terminal: `en` als Antwort auf die erste Frage. Browser und Desktop-App: Knopf auf der ersten Seite von `/setup` |

## Ein neuer Text

Der deutsche Text ist der Schlüssel, die englische Fassung steht in `en.json` (`python` oder `web`).

| Wo | Schreibweise |
|---|---|
| Python | `T("{0} fehlt", name)`: Werte immer als `{0}`, nie als f-String |
| Python, Konstante | `N_("Dienste")` markiert, `T(KONSTANTE)` übersetzt beim Anzeigen |
| JavaScript | ``T`${name} fehlt` `` aus `text.js` |
| HTML vom Server (`static/*.html`) | `{{Suchen}}`, ausgeliefert mit `page(datei)`; Texte für das Skript der Seite als `data-…` |
| Seite ohne Server (`web/installer/index.html`, steckt auch in der Desktop-App) | `data-t` am Element, ``T`…` `` im Skript, englische Fassung im Block `id="en"` der Seite |

`tests/test_localui/test_language.py` wird rot, wenn eine Übersetzung fehlt, übrig ist, andere Platzhalter hat oder ein deutscher Text ohne `T` dazukommt.
Er prüft ganz `tb_core` und jede andere Datei, die `T` von hier holt: `from toolboxv2.tb_core.lang import T`, auch in einem Mod, und sie ist dabei.

## Bleibt, wie es geschrieben ist

- Namen und Beschreibungen von Abläufen, Funktionen, Mods, Features und Diensten; Hilfetexte der übrigen `tb`-Befehle
- Dateien, die schon angelegt sind: Ein Ablauf behält die Sprache, in der er entstand
- Zeilen, die `installer.sh` und `installer.ps1` selbst ausgeben (englisch), und `tb --test`
- Ältere Mods und Seiten, bis sie das nächste Mal geändert werden
- Meldungen von Python, Pydantic und fremden Programmen
