# Sprache von Web-Oberfläche und CLI

Manifest: `app.language` = `de` (Vorgabe) oder `en`. Eine Änderung gilt sofort, die Seite im Browser lädt dafür neu.

| Weg | |
|---|---|
| Web | Einstellungen › Sprache |
| Terminal | `tb manifest set app.language en` oder F8 › manifest › app |
| Erster Start | `en` als Antwort auf die erste Frage |

## Ein neuer Text

Der deutsche Text ist der Schlüssel, die englische Fassung steht in `en.json` (`python` oder `web`).

| Wo | Schreibweise |
|---|---|
| Python | `T("{0} fehlt", name)`: Werte immer als `{0}`, nie als f-String |
| Python, Konstante | `N_("Dienste")` markiert, `T(KONSTANTE)` übersetzt beim Anzeigen |
| JavaScript | ``T`${name} fehlt` `` aus `text.js` |
| `index.html` | `{{Suchen}}` |

`tests/test_localui/test_language.py` wird rot, wenn eine Übersetzung fehlt, übrig ist, andere Platzhalter hat oder ein deutscher Text ohne `T` dazukommt.

## Bleibt, wie es geschrieben ist

- Namen und Beschreibungen von Abläufen, Funktionen, Mods, Features und Diensten; Hilfetexte der übrigen `tb`-Befehle
- Dateien, die schon angelegt sind: Ein Ablauf behält die Sprache, in der er entstand
- Die Seiten `/setup` und `/account`: Sie gehören auch zur Desktop-App und zu SimpleCore Web
- Meldungen von Python, Pydantic und fremden Programmen
