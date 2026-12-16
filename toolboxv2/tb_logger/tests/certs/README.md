Test-only certificates for tb_logger/tests (OODA 3). Not secret, never used outside tests.

| Datei | Inhalt |
|---|---|
| `ca.pem` | eigene Test-CA (Schlüssel verworfen) |
| `server.pem`, `server.key` | Server-Zertifikat für `127.0.0.1`/`localhost`, signiert von `ca.pem`, gültig 100 Jahre |
