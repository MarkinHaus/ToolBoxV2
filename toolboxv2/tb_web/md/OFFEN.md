# tb_web: Offene Punkte

Stand 2026-12-29. Die Phasen 1–9 sind fertig, nichts hier verhindert den Einsatz auf deinem Rechner. **Vor einem öffentlichen Server Abschnitt 1 erledigen.**

## 1. Vor einem öffentlichen Server

| Punkt | Was zu tun ist |
|---|---|
| ContainerManager läuft ohne eigene Angabe mit dem bekannten Schlüssel `admin-change-me` | `CONTAINER_ADMIN_KEY` setzen. Besser: ohne eigenen Schlüssel nicht starten |
| LLM-Gateway hat ebenso `sk-admin-change-me-on-first-run`, Postgres in `compose.yaml` `change-me` | eigene Werte setzen, später erzwingen |
| `cookie_secure` steht auf `false` | mit HTTPS im Manifest `auth.session.cookie_secure: true` und `app.environment: production` |
| Alte nginx-Datei bleibt beim Umstieg stehen | einmal `tb workers nginx-config --force`, dann certbot erneut. Das bringt auch die offen gehaltenen Verbindungen |
| `docker compose` startet nur noch mit Geheimnissen in `.env` | Werte eintragen, `compose.yaml` nennt sie beim Start |

## 2. Entscheidung nötig

| Frage | Heute | Empfehlung |
|---|---|---|
| Sollen isaa-Chats einen Besitzer haben? | wer sich im Netz an einer isaa UI anmelden darf, sieht alle Chats | ja, sobald mehr als eine Person sie nutzt |
| Sollen API-Schlüssel nutzbar werden? | sie werden geprüft, aber es gibt keinen Weg, einen anzulegen | Befehl dafür bauen oder die Prüfung löschen |
| Manifest-Felder ohne Wirkung löschen? `static_enabled`, `ssl_enabled`, `listen_ssl_port`, `live_dashboard_key`, `ws_require_auth`, `ws_allow_anonymous` | werden gelesen und nie benutzt | löschen, mit Hinweis im Log wie bei `workers.websocket` |

## 3. Fehlt noch

| Punkt | Bemerkung |
|---|---|
| Knopf zum Abgeben und Zurückholen eines Agentenlaufs | die Adressen gibt es: `/api/chats/<id>/to_background`, `/api/agent_runs/<id>/take_back` |
| Zurückholen bei mehreren isaa-UI-Prozessen | geht nur in dem Prozess, mit dem der Chat verbunden ist |
| Test: Weiterschreiben im Chat, während der abgegebene Lauf noch rechnet, startet ihn nicht doppelt | im Code sichergestellt, ungeprüft |
| Leistung: neue Verbindung je Anfrage **direkt** am Worker, ohne nginx | etwa 15–20 % langsamer als eine offene. Browser und unser Client halten Verbindungen offen, nginx jetzt auch |

## 4. Kleinere alte Fehler

| Punkt | Wo |
|---|---|
| `validate_session` ohne Token antwortet mit 500 statt 401 | `mods/CloudM/auth/api_session.py` |
| Hängt der Vermittler von tb_com, kommen Rundrufe an andere Worker erst nach seinem Ende wieder an | `tb_com` |
| Senden mehrere Fäden eines Prozesses gleichzeitig auf **denselben** Kanal, verwirft der Empfänger überholte Nachrichten als Wiederholung. `web.push` sendet deshalb einzeln, andere Kanäle sind betroffen | `tb_com/client.py`, `send` und `_enqueue` |
| Das Docker-Abbild lässt sich nicht bauen: `COPY … toolboxv2/favicon.ico`, die Datei gibt es im Repo nicht | `Dockerfile.toolbox` |
| Ohne Schreibrecht in `site-packages` startet `tb local-ui` nicht, es will dort `docs/` anlegen | `utils/extras/mkdocs.py` |
| OBS zeigt jeden Werkzeugaufruf doppelt, einmal mit und einmal ohne Dauer. Schon so aufgezeichnet | Aufzeichnung der Läufe in isaa |
| `flows/isaa/atomic_icli.json` nennt alte Pfade | erzeugte Datei, neu erzeugen |
| `mods/icli_web/voice.py` ist nirgends angeschlossen | anschließen oder löschen |
| Schutz gegen fremde Seiten greift im LAN ohne HTTPS nur teilweise | mit HTTPS vollständig |

## 5. Nicht geprüft

Windows, macOS, Docker, die gebaute Desktop-App, die Rust-Übersetzung und die echte Anmeldung bei Discord und Google. Desktop-App und Server zusammen aktualisieren: Die neue Oberfläche braucht einen Server mit tb_web.
