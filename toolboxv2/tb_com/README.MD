# tb_com

Verbindet ToolBox-Prozesse: Nachrichten, große Daten und Aufgaben, auf einem Rechner und zwischen gekoppelten Rechnern. Immer verschlüsselt. Source of Truth: [`specs.md`](md/specs.md).

## Nutzung

```python
from toolboxv2 import tb_com
com = tb_com.open(app.id)                       # einmal je Prozess

com.openchannel("news", lambda m: print(m.data, m.sender))
com.send("news", {"text": "hallo"})             # -> Zahl der Empfänger

com.register("render", render, reach="global")  # Funktion anbieten
bild = com.run("render", {"id": 7}, reach="global").result()    # oder: await com.run(...)

with open("film.mp4", "rb") as f:               # große Daten, ohne alles im Speicher
    com.send_stream("werkstatt", "film", f)

tb_com.share(com, store, "notizen", ["werkstatt"])   # tb_data-Namensraum auf zwei Rechnern gleich halten
```

**Wie weit?** `reach="prozess" | "lokal" | "netzwerk" | "global"`. Standard ist überall `lokal`: Ohne Angabe verlässt nichts den Rechner. Sender **und** Empfänger müssen die Ebene erlauben.

**Dauert eine Aufgabe lange?** tb_com fragt nach dem 1,7-fachen der üblichen Zeit nach (`task.status`, `task.on_status(cb)`). Ein Fehler kommt erst, wenn der Prozess (`ProcessLost`) oder der Rechner (`NodeLost`) weg ist.

## Zwei Rechner koppeln

```bash
tb com invite --run render --channel news
```

druckt einen Text (`tbc1-…`, gilt 10 Minuten, genau einmal). Auf dem anderen Rechner:

```bash
tb com join tbc1-…
```

Der neue Rechner darf nur, was die Einladung nennt. In die Gegenrichtung darf erst einmal niemand etwas. Ändern geht mit `tb com allow <node> --run …`, im Manifest unter `com.nodes` oder in der Liste (`tb com` im Terminal).

| Wo stehen die Rechner? | Einstellung im Manifest |
|---|---|
| im selben Netz | bei einem von beiden `com.listen: lan` |
| in verschiedenen Netzen | auf einem erreichbaren Rechner `tb com relay`, bei beiden `com.relay: host:9010`. Wenn die Router es zulassen, läuft es danach direkt |

Den ersten Node am Relay freigeben: `tb com relay allow <node>` (den Schlüssel zeigt `tb com status`). Das Relay sieht, wer wann mit wem wie viel spricht, nie den Inhalt.

## Befehle

| Befehl | Wirkung |
|---|---|
| `tb com` | Seite „Nodes“ im Terminal: `e` Rechte, `n` einladen, `j` beitreten, `b` sperren |
| `tb com status` · `nodes` | wer ist da · gekoppelte Nodes mit Weg und Rechten |
| `tb com invite` · `join <text>` | koppeln, Rechte mit `--run`, `--channel`, `--stream` |
| `tb com allow <node>` · `block <node>` | Rechte ersetzen · für immer sperren |
| `tb com relay [--port]` · `relay allow <node>` | eigenes Relay |
| `tb com hub` | Vermittler als eigener Prozess, falls der erste ToolBox-Prozess ihn ausbremst |

Exit: 0 ok, 1 Fehler, 2 Bedienfehler.

## Wichtig

- **`TB_HOME/.info/tb_com.key` ist die Identität dieses Rechners.** Wer die Datei hat, kommt überall herein, wo dieser Rechner hereindarf. Geht sie verloren, muss neu gekoppelt werden.
- Wer eine Aufgabe ausführt, sieht ihre Daten im Klartext. Fremden Rechnern nur verschlüsselte tb_data-Pakete ohne Schlüssel geben.
- `retry=True` nur für Funktionen, die gefahrlos zweimal laufen dürfen.
- Nach `os.fork()` im Kind neu öffnen.
- Tests: `tb --test com`.
