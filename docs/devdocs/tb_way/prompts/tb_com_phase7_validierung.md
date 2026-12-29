# Start-Prompt: tb_com Phase 7 — auf Windows und in der Sandbox validieren

> Für isaa. In eine neue Session kopieren. Ab „---“ ist das der Prompt.

---

Du validierst **`tb_com`** (Phase 7): auf meinem **Windows-Rechner**, in deiner **Sandbox** (Linux) und **zwischen beiden**. Am Ende bekomme ich einen Bericht, dem ich ansehe, ob ich tb_com freigeben kann.

**Du prüfst, du reparierst nicht.** Kein Produktcode, keine Testdatei, kein Commit, kein Push. Ein Fund wird gemeldet, mit Beleg und Weg zum Nachstellen.

## 1. Regeln

1. **Nichts behaupten, was du nicht gesehen hast.** Zu jedem Ergebnis gehören Befehl, Exit-Code und die entscheidenden Zeilen der Ausgabe. Was nicht lief, heißt „blockiert“ (mit Grund), nie „ok“. Übersprungene Tests zählst du einzeln auf.
2. **Rot heißt: noch einmal, allein.** Wiederhole einen roten Test 3 ×. Immer rot = Fund. Manchmal rot = **auch ein Fund** („instabil, x von 4“), nicht wegerklären. Tests nie ändern, überspringen oder ihre Grenzen anheben.
3. **Meine echten Daten bleiben unberührt.** Jeder Handversuch läuft mit eigenem `TB_HOME` in einem neuen Ordner. Setze es in **jedem** Shell-Aufruf neu und prüfe es vor `tb com invite`, `join`, `allow` und `block`.
4. **Beende nur Prozesse, die du gestartet hast**, über ihre PID. Nie alle `python.exe`.
5. **Firewall, Admin-Rechte, Router, Installationen auf Windows: erst mich fragen.** Schalte die Firewall nie ab. Fragt Windows beim Start nach dem Netzwerkzugriff, sag mir Bescheid und warte.
6. Einladungen (`tbc1-…`) und `tb_com.key` sind Geheimnisse. Sie kommen nicht in den Bericht.
7. `tb --test com` läuft allein: nichts anderes nebenher, auch nicht in der Sandbox, denn sie teilt sich die CPU mit Windows. Einige Tests messen Zeiten.
8. Lange Läufe im Hintergrund starten und in eine Datei schreiben, dann die Datei lesen. Eine stille Shell heißt nicht, dass der Lauf fertig ist.

## 2. Vorher lesen

`toolboxv2/tb_com/README.MD` (Bedienung) · `specs.md` (**gilt**; §15 = Zielwerte) · `P5_bericht.md` §5 · `P6_bericht.md`. Weicht das Verhalten von den Specs ab, ist es ein Fund, auch wenn alle Tests grün sind.

## 3. Schritt 0: Stand feststellen

Schreibe auf: Windows-Version, Python-Version, CPU-Kerne, `git log -1`, `git status --short`. Prüfe, dass `toolboxv2/tb_com/hub.py` und `toolboxv2/tb_core/cliAdapter/tools/com.py` da sind. Fehlt eine, hör auf und sag es mir: Dann sind die Patches nicht angewendet.

Nimm für alles das Python der Projekt-Umgebung (unten `PY`), z. B. `.venv\Scripts\python.exe`. `PYTHONUTF8` bleibt überall ungesetzt: tb_com und die Tests sollen so laufen wie bei mir. Lege einen Arbeitsordner **außerhalb** des Projekts an (unten `W`) und schreibe Anhang A als `feldtest.py` hinein.

**Sandbox:** `sandbox_connect`, dann den Stand hinüberbringen: nur was Git kennt, dazu neue Dateien in `tb_com` und `tb_core`. So kommen keine Schlüssel mit, und es geht auch, wenn die Patches noch nicht committet sind. Der eigene Index lässt deinen Git-Zustand unberührt. In **einem** PowerShell-Aufruf, im Projekt:

```powershell
$env:GIT_INDEX_FILE = "$W\idx"
git read-tree HEAD
git add -u
git add toolboxv2/tb_com toolboxv2/tb_core
$t = git write-tree
Remove-Item Env:GIT_INDEX_FILE
git archive --format=tar.gz -o "$W\tb.tar.gz" $t
```

Danach `sandbox_import`, entpacken und dort eine eigene Umgebung anlegen (Python ≥ 3.10):

```bash
python3 -m venv venv && venv/bin/pip install -e . pytest pytest-xdist pytest-timeout pytest-asyncio
```

Kontrolle: Die Prüfsumme von `toolboxv2/tb_com/hub.py` ist auf beiden Seiten gleich (Zeilenenden beachten: `git archive` liefert den Stand aus Git).

## 4. Schritt 1: Testläufe

| # | Wo | Befehl | Erwartet |
|---|---|---|---|
| T1 | Windows | `PY -m toolboxv2 --test com` | 147 Tests, alle grün. Schreibe die Gesamtdauer auf und die Zeile „Schreibschutz: …“, falls sie erscheint. Übersprungen werden dürfen nur Tests mit Grund „nur unter Linux/Unix/fork“ |
| T2 | Windows | T1 noch 2 × | gleiches Ergebnis |
| T3 | Windows | `PY -m toolboxv2 --test localui manifest` | `test_com_tool.py` und die Manifest-Tests grün. Andere rote Tests nur auflisten |
| T4 | Sandbox | `venv/bin/python -m toolboxv2 --test com`, 2 × | 147 Tests, rot höchstens K2. `NatTest` braucht root, `unshare`, `ip`, `iptables`; sonst übersprungen mit Grund |

**Schon bekannt, nicht suchen, nur bestätigen:**

| | Test | Ursache |
|---|---|---|
| K2 | `test_one_gib_fast_and_small_memory` verfehlt auf manchen CPUs 200 MiB/s | Die Prüfsumme SHA-256 bremst, wenn die CPU keine Befehle dafür hat (Linux: `grep -c sha_ni /proc/cpuinfo` ist 0). Gemessen: 180 statt 200 MiB/s |
| K4 | `test_tb_start_creates_no_backslash_entries` (Manifest) ist rot, auch unter Linux | `.info/pids` fehlt nach `tb manifest validate`; nicht tb_com |

**Zweiter Durchgang:** Der erste fand F-Hub1 und Läufe von 35 Minuten. Beides ist behoben, Ursachen in `toolboxv2/tb_com/P7_bericht.md`. Wiederhole T1–T4 und **S1** (Dienst A hart beenden und neu starten: B muss weiterarbeiten). S2–S5 waren in Ordnung und brauchen nur einen kurzen Gegentest.

Dauert `com` auf Windows noch über 5 Minuten, miss getrennt und melde die Zahlen, ändere nichts:

```powershell
Measure-Command { PY -c "import toolboxv2.__main__" }
Measure-Command { PY -m toolboxv2 --test com -- --collect-only -q -n0 }
Measure-Command { git status --porcelain --untracked-files=all }
```

Zum Umlauf (p50 war 1,7–2,15 ms) miss einmal rohes ZMQ, damit klar ist, wie viel davon tb_com ist: ROUTER und DEALER in zwei Threads über `tcp://127.0.0.1`, 500 × hin und zurück, p50 und p99.

## 5. Schritt 2: Zwei ToolBoxen auf Windows

Lege `W\A` und `W\B` an, je mit einer `tb-manifest.yaml`:

```yaml
com:
  listen: local
```

1. In zwei Hintergrundprozessen mit `TB_HOME=W\A` und `TB_HOME=W\B`: `PY feldtest.py dienst`. Ausgabe in Dateien, PIDs merken, auf `BEREIT` warten.
2. Mit `TB_HOME=W\A`: `PY -m toolboxv2 com invite --no-wait --run "ft.*" --channel "ft.*" --stream "ft.*"`
3. Mit `TB_HOME=W\B`: `PY -m toolboxv2 com join <einladung> --run "ft.*" --channel "ft.*" --stream "ft.*"`. Dieselbe Einladung ein zweites Mal: muss mit Exit 1 scheitern.
4. `PY -m toolboxv2 com nodes` auf beiden Seiten zeigt den Namen der anderen Seite, den Weg und die Rechte.
5. Mit `TB_HOME=W\B`: `PY feldtest.py pruefe <name von A>`, danach umgekehrt aus A. Beide müssen mit `ERGEBNIS alles OK` und Exit 0 enden.

Danach die Störungen, jede einzeln:

| # | Was | Erwartet |
|---|---|---|
| S1 | Dienst A hart beenden (`Stop-Process -Id <PID> -Force`), neu starten | `pruefe` aus B ist wieder ganz OK, ohne neu zu koppeln |
| S2 | in `W\A\tb-manifest.yaml` die letzte Zeile kaputt machen, während alles läuft | `pruefe` aus B weiter OK, Fehler steht im Log von A. Danach wieder richtig stellen |
| S3 | in A bei `com.nodes` das Recht `run` auf `[]` setzen | nach spätestens 5 s: `aufgabe` aus B scheitert mit `NotAllowed` |
| S4 | mit `TB_HOME=W\A`: `tb com block <name von B>` | B kommt nicht mehr herein, auch nicht nach Neustart beider Dienste |
| S5 | Bedienfehler: `tb com quatsch`, `tb com join`, `tb com` mit umgeleiteter Eingabe | Exit 2, eine verständliche Zeile, kein Traceback |

**Von Hand, mit mir:** Seite `tb com` in einem echten Windows-Terminal (`n`, `j`, `e`, `b`, Esc) und Strg+C bei `tb com hub` und `tb com relay` (endet sofort, ohne Traceback). Gib mir dafür die genauen Befehle samt `TB_HOME` und frag mich, was ich gesehen habe.

## 6. Schritt 3: Windows ↔ Sandbox

Das ist der wichtigste Teil: zwei Systeme, ein echtes Netz dazwischen. Nimm neue Ordner (`W\C` auf Windows, `C` in der Sandbox).

**V1 direkt.** Windows `listen: lan` und fester `port: 47100`, Sandbox `listen: local`. Windows lädt ein, die Sandbox tritt bei (Rechte wie in §5, auf beiden Seiten). Dann `pruefe` in **beide** Richtungen. Kommt keine Verbindung zustande, prüfe der Reihe nach und schreib auf, wo es hängt: Lauscht der Port? Erreicht die Sandbox `<Windows-IP>:47100`? Wenn nicht: Firewall (Regel 5) oder ein falscher Netzwerkadapter in der Einladung, etwa VPN, WSL oder Hyper-V. Letzteres ist ein **Fund**.

**V2 über das Relay.** Neue Ordner auf beiden Seiten, überall `listen: local`. Auf Windows zusätzlich mit eigenem `TB_HOME`: `tb com relay`. Beide Seiten setzen `com.relay: "<Windows-IP>:9010"`. Den Schlüssel des Windows-Nodes (`tb com status`, Zeile `node`) am Relay freigeben: `tb com relay allow <schlüssel>`, mit dem `TB_HOME` des Relays. Dann koppeln und `pruefe` in beide Richtungen. Notiere den Weg (`relay` oder `direkt`); beides ist richtig.

**V3 Störung.** Während `pruefe <node> 1000` aus der Sandbox einen Strom schickt, den Windows-Dienst hart beenden. Erwartet: klarer Fehler (`StreamBroken` oder `NodeLost`) in höchstens 20 s, kein Hängen. Nach dem Neustart verbindet es sich von selbst.

**V4 Mitlesen.** Wenn du in der Sandbox `tcpdump` hast: eine Nachricht mit dem Wort `GEHEIMES-WORT` schicken und zeigen, dass es im Mitschnitt nicht vorkommt. Sonst „blockiert“.

## 7. Schritt 4: Messwerte gegen specs §15

| Wert | Ziel | Windows allein | Sandbox allein | Windows ↔ Sandbox |
|---|---|---|---|---|
| Umlauf p50 / p99 | 1 / 5 ms (zwei Prozesse, **ein** `TB_HOME`) | | | nur berichten |
| Strom 1 GiB | ≥ 200 MiB/s, ≤ 64 MiB Speicherzuwachs | | | nur berichten |

Miss die ersten beiden Spalten selbst, je 3 ×, mit Prozessen im selben `TB_HOME`; Vorlage sind `test_round_trip_time` (erlaubt das Doppelte des Ziels) und `test_one_gib_fast_and_small_memory`. Höchster Speicherstand unter Windows: `psutil.Process().memory_info().peak_wset`, vorher und nachher. `pruefe` misst zwischen zwei Nodes und ist deshalb langsamer; diese Zahlen gehören in die dritte Spalte. Verfehlte Ziele sind Funde.

## 8. Abschluss

1. Deine Prozesse beenden (PIDs), dann nur die Ordner löschen, die du angelegt hast. Zeig, dass `git status --short` auf Windows so aussieht wie in Schritt 0.
2. Bericht als `P7_bericht_isaa.md` in `W`, nicht ins Projekt. Höchstens 6 Minuten Lesezeit:

| Abschnitt | Inhalt |
|---|---|
| Ergebnis | ein Satz: freigeben, freigeben mit Einschränkung oder nicht freigeben, und warum |
| Prüfungen | jede Nummer (T1–T4, S1–S5, V1–V4, §7): ok / rot / instabil / blockiert, mit Beleg |
| Funde | Nummer, Schwere (Sicherheit, Datenverlust, Absturz, Bedienung, Text), Nachstellen in höchstens 5 Schritten, erwartet, gesehen, vermutete Stelle `datei:zeile` |
| Nicht geprüft | alles, was offen blieb. macOS und zwei Rechner hinter echten Routern stehen dort auf jeden Fall |

Sag nach jedem Schritt in zwei Sätzen, was herauskam, und mach weiter. Halte nur an, wenn du mich brauchst (Regel 5, Handprüfung) oder ein Fund den Rest sinnlos macht. **Beginne mit Schritt 0.**

## Anhang A: `feldtest.py`

```python
"""tb_com Feldtest.  dienst: anbieten, laeuft bis Strg+C.  pruefe <node> [MiB]: die Gegenseite pruefen."""
import hashlib
import io
import os
import platform
import sys
import threading
import time

from toolboxv2 import tb_com

com = tb_com.open("feldtest")
bad = []


def dienst():
    sums = []

    def fail():
        raise ValueError("absichtlich")

    def new():                      # frischer Name: tb_com kennt die echte Dauer noch nicht
        name = f"ft.langsam{time.time_ns()}"
        com.register(name, lambda: time.sleep(5) or "fertig", reach="global", expect_s=1)
        return name

    def stream(s):
        h = hashlib.sha256()
        while d := s.read(1 << 20):
            h.update(d)
        sums.append(h.hexdigest())
    com.register("ft.add", lambda a, b: a + b, reach="global")
    com.register("ft.wer", lambda: [platform.system(), os.getpid()], reach="global", expect_s=1)
    com.register("ft.neu", new, reach="global")
    com.register("ft.fehler", fail, reach="global")
    com.register("ft.summe", lambda: sums[-1], reach="global")
    com.register("geheim", lambda: "darf niemand sehen", reach="global")
    com.register("ft.lokal", lambda: "nur dieser Rechner")
    com.openchannel("ft.ping", lambda m: com.send("ft.pong", m.data, to=m.sender), reach="global")
    com.on_stream("ft.strom", stream, reach="global")
    print("BEREIT", platform.system(), com.get_address("global"), flush=True)
    while not com.closed:
        time.sleep(1)


def check(name, fn, want=None):
    """want: erwarteter Fehlertyp; sonst muss fn etwas Wahres liefern."""
    try:
        got = fn()
        ok = want is None and bool(got)
    except Exception as e:
        got, ok = f"{type(e).__name__}: {e}", want == type(e).__name__
    bad.extend([] if ok else [name])
    print("OK  " if ok else "ROT ", name, "|", str(got)[:200], flush=True)


def pruefe(node, mib=200):
    end = time.monotonic() + 30
    way = None
    while not way and time.monotonic() < end:
        way = next((n["way"] for n in com.status()["nodes"] if n["name"] == node), None)
        time.sleep(0.2)
    check("verbunden", lambda: way)
    check("aufgabe", lambda: com.run("ft.add", {"a": 2, "b": 3}, to=node).result(10) == 5)
    check("andere seite", lambda: com.run("ft.wer", to=node).result(10))
    check("fehler kommt an", lambda: com.run("ft.fehler", to=node).result(10), "TaskFailed")
    check("ohne recht", lambda: com.run("geheim", to=node).result(10), "NotAllowed")
    check("nur lokal angeboten", lambda: com.run("ft.lokal", to=node).result(10), "NoWorker")

    def slow():
        seen = []
        t = com.run(com.run("ft.neu", to=node).result(10), to=node).on_status(lambda s: seen.append(s))
        return t.result(20) == "fertig" and seen and f"{len(seen)} Statusmeldungen, die Aufgabe lief weiter"
    check("status nach 1,7x", slow)

    def cancel():
        t = com.run(com.run("ft.neu", to=node).result(10), to=node)
        time.sleep(1)
        t.cancel()
        t.result(10)
    check("abbrechen", cancel, "TaskCancelled")

    def ping():
        hit, times = threading.Event(), []
        com.openchannel("ft.pong", lambda m: hit.set(), reach="global")
        for i in range(500):
            hit.clear()
            start = time.perf_counter()
            com.send("ft.ping", i, to=node)
            if not hit.wait(5):
                raise TimeoutError(f"keine Antwort auf Nachricht {i}")
            times.append((time.perf_counter() - start) * 1000)
        times.sort()
        return f"p50 {times[250]:.2f} ms, p99 {times[494]:.2f} ms"
    check("umlauf", ping)

    def stream():
        data = os.urandom(1 << 20) * int(mib)
        start = time.perf_counter()
        com.send_stream(node, "ft.strom", io.BytesIO(data))
        took = time.perf_counter() - start
        same = com.run("ft.summe", to=node).result(10) == hashlib.sha256(data).hexdigest()
        return same and f"{int(mib) / took:.0f} MiB/s ueber {way}, Pruefsumme gleich"
    check("strom", stream)
    print("ERGEBNIS", "alles OK" if not bad else f"ROT: {bad}", flush=True)
    return bool(bad)


try:
    code = pruefe(*sys.argv[2:]) if sys.argv[1] == "pruefe" else dienst()
except KeyboardInterrupt:
    code = 0
com.close()
sys.exit(code or 0)
```
