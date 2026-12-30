"""Funde der Sicherheitspruefung (P7_bericht.md): jeder Angriff einzeln, aus dem Netz und mit echten Verbindungen."""
import socket
import time

from ._helpers import Refused, WebCase, Ws, http, lan_ip

SETUP = '''
import os, tempfile, threading
from pathlib import Path
from toolboxv2 import Result
ORDNER = Path(os.environ["TB_HOME"]) / "ablage"
(ORDNER / "web").mkdir(parents=True)
(ORDNER / "geheim.txt").write_text("streng geheim")
(ORDNER.parent / "aussen.txt").write_text("ausserhalb")
os.symlink(ORDNER.parent / "aussen.txt", ORDNER / "link.txt")
app.mount_static("/ablage", str(ORDNER))
app.mount_static("", str(ORDNER))

@app.get("/web/admin", auth=True)
def web_admin(): return "drin"
@app.post("/main-loeschen", auth=True)
def main_loeschen(): return "drin"
@app.websocket("/ws/zimmer/{name}")
class Raum:
    async def on_message(self, payload, session, conn_id, request): return {"drin": True}

zu_app = FastTB("Zu"); zu_app.auth = True
@zu_app.get("/unter")
def unter(): return "drin"
@zu_app.websocket("/ws/open_unter")
class Unter:
    async def on_message(self, payload, session, conn_id, request): return {"drin": True}
(ORDNER.parent / "unterdateien").mkdir()
(ORDNER.parent / "unterdateien" / "a.txt").write_text("Datei der Unter-App")
zu_app.mount_static("/unterdateien", str(ORDNER.parent / "unterdateien"))

@app.get("/merken/{n}", auth=False)
def merken(n, request): return {"pfad": request.path}
gelaufen = []
@tb.tb(mod_name="Probe", name="zaehl", api=True)
def zaehl(): gelaufen.append(1); return Result.ok("ok")
@app.websocket("/ws/nutzer", auth=True)
class Nutzer:
    async def on_message(self, payload, session, conn_id, request):
        return {"user": app.runs.start("schnell", n=1).user}
@app.sse("/strom_nutzer", auth=True)
async def strom_nutzer():
    yield {"user": app.runs.start("schnell", n=1).user}
@app.background("schnell")
async def schnell(run, n): return n
app.auth = False
assert app.mount_app(zu_app, "zu", "app:zu") == []
app.auth = None
'''


class SecurityCase(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.lan = lan_ip()
        cls.p = cls.spawn()
        cls.p.do(SETUP)
        cls.p.serve()
        cls.port = cls.p.port
        cls.user, cls.admin = cls.p("login('nutzer')"), cls.p("login('chef', -1)")

    def raw(self, path, method="GET", host="fremd"):
        """Adresse genau so senden, wie sie da steht (urllib raeumt `..` nicht auf, manche Clients schon)."""
        with socket.create_connection((self.lan, self.port), timeout=10) as s:
            s.sendall(f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode())
            data = b""
            while part := s.recv(65536):
                data += part
        return int(data.split()[1]), data.decode("utf-8", "replace")

    def cookie(self, token):
        return {"Cookie": http(self.port, "/wer", token=token).headers["Set-Cookie"].split(";")[0]}


class DoorTest(SecurityCase):

    def test_placeholder_value_cannot_open_a_ws_route(self):
        for path in ("/ws/zimmer/eins", "/ws/zimmer/open1", "/ws/zimmer/open/"):
            with self.subTest(path):
                try:
                    ws = Ws(self.port, path, host=self.lan)
                except Refused:
                    continue
                self.assertEqual(ws.code(), 1008)
                ws.close()

    def test_routes_that_look_like_login_files_keep_their_lock(self):
        self.assertEqual(self.raw("/web/admin")[0], 401)
        self.assertEqual(self.raw("/main-loeschen", "POST")[0], 401)

    def test_dots_do_not_get_around_the_login(self):
        self.assertEqual(self.raw("/geheim.txt")[0], 401)
        for path in ("/web/../geheim.txt", "/web/%2e%2e/geheim.txt", "/web/%252e%252e/geheim.txt",
                     "/web/..%5cgeheim.txt", "/web/%2e%2e/aussen.txt"):
            with self.subTest(path):
                status, text = self.raw(path)
                self.assertIn(status, (400, 401, 404))
                self.assertNotIn("geheim\n", text + "\n")

    def test_link_out_of_the_folder_is_not_served(self):
        self.assertEqual(http(self.port, "/ablage/geheim.txt").status, 200)
        self.assertEqual(http(self.port, "/ablage/link.txt").status, 404)

    def test_sub_app_brings_its_lock_along(self):
        """Die Unter-App verlangt Anmeldung, auch wenn die aufnehmende App keine verlangt."""
        self.p.do("app.auth = False")
        try:
            self.assertEqual(http(self.port, "/unter").status, 401)
            self.assertEqual(http(self.port, "/unterdateien/a.txt").status, 401)
            self.assertEqual(http(self.port, "/unter", token=self.user).status, 200)
            self.assertEqual(http(self.port, "/unterdateien/a.txt", token=self.user).status, 200)
            ws = Ws(self.port, "/ws/open_unter")
            self.assertEqual(ws.code(), 1008)
            ws.close()
        finally:
            self.p.do("app.auth = None")

    def test_path_is_decoded_once(self):
        """Sonst sieht nginx einen anderen Pfad als der Worker, und seine Bremse greift nicht."""
        self.assertEqual(http(self.port, "/merken/a%2562").json["pfad"], "/merken/a%62")
        self.assertEqual(self.raw("/%2561pi/ping")[0], 404)

    def test_link_on_a_foreign_page_runs_nothing(self):
        head = {**self.cookie(self.admin), "Sec-Fetch-Site": "cross-site"}
        for prefix in ("/api", "/sse"):
            self.assertEqual(http(self.port, f"{prefix}/Probe/zaehl", headers=head).status, 403)
        self.assertEqual(self.p("len(gelaufen)"), 0)
        self.assertEqual(http(self.port, "/api/Probe/open_wer", headers=head).status, 200)
        head["Origin"] = "http://tauri.localhost"               # die Desktop-App ist erlaubt
        self.assertEqual(http(self.port, "/api/Probe/zaehl", headers=head).status, 200)

    def test_foreign_name_for_this_machine_is_no_own_origin(self):
        """DNS-Rebinding: evil.test zeigt auf 127.0.0.1."""
        head = {"Host": f"evil.test:{self.port}", "Origin": f"http://evil.test:{self.port}"}
        with self.assertRaises(Refused):
            Ws(self.port, "/ws/frei", headers=head)
        a = http(self.port, "/post", data={"name": "x"}, headers=head)
        self.assertEqual((a.status, a.headers["Access-Control-Allow-Origin"]), (403, None))

    def test_origins_that_only_start_like_localhost(self):
        for origin in ("http://localhost:1.evil.test", "http://localhost:80@evil.test", "http://localhost.evil.test"):
            with self.subTest(origin):
                self.assertEqual(http(self.port, "/post", data={"name": "x"}, headers={"Origin": origin}).status, 403)
        a = http(self.port, "/post", data={"name": "x"}, headers={"Origin": "http://localhost:3000"})
        self.assertEqual((a.status, a.headers["Vary"]), (200, "Origin"))


class LoginTest(SecurityCase):

    def bridge(self, redirect):
        """Die Seite nach einer geglueckten Anmeldung; Name mit Skript darin."""
        self.p.do(f"""
            import asyncio, types
            async def seite():
                return app._server.worker._auth_handler._handle_oauth_result(
                    Result.ok({{"user_id": "u", "username": "</script><script>alert(1)</script>", "access_token": "TOKEN",
                      "refresh_token": "R", "redirect_after": {redirect!r}}}),
                    types.SimpleNamespace(environ={{"HTTP_HOST": "meine.test", "REMOTE_ADDR": "203.0.113.5"}}))
            html = asyncio.run(seite())[2]
        """)
        return self.p("html.decode() if isinstance(html, bytes) else html")

    def test_tokens_never_go_to_a_foreign_site(self):
        for bad in ("https://evil.test", "https://meine.test.evil.test", "//evil.test", "javascript:alert(1)"):
            with self.subTest(bad):
                self.assertIn('"redirect_after": ""', self.bridge(bad))
        for good in ("http://tauri.localhost", "http://127.0.0.1:8765", "https://meine.test"):
            with self.subTest(good):
                self.assertIn(f'"redirect_after": "{good}"', self.bridge(good))

    def test_name_cannot_break_out_of_the_page(self):
        self.assertNotIn("<script>alert", self.bridge(""))

    def test_after_logout_the_old_cookie_is_worthless_everywhere(self):
        other = self.spawn()
        other.do("""
            @app.websocket("/ws/wer", auth=True)
            class Wer:
                async def on_message(self, payload, session, conn_id, request): return {"user": session["user_id"]}
        """)
        other.serve()
        head = self.cookie(self.user)
        self.assertEqual(http(other.port, "/wer", headers=head).json["user"], "id-nutzer")
        ws = Ws(other.port, "/ws/wer", headers=head)
        ws.send({})
        self.assertEqual(ws.recv(), {"user": "id-nutzer"})
        self.assertEqual(http(self.port, "/web/logoutS", headers=head).status, 302)
        for port in (self.port, other.port):
            self.assertEqual(http(port, "/wer", headers=head).json["user"], "")
        self.assertEqual(ws.code(), 1008)
        ws.close()

    def test_cookie_from_a_token_ends_too(self):
        value = self.cookie(self.admin)["Cookie"]
        exp = self.p(f"app._server.worker._session_manager.cookie_session.get_from_cookie_header({value!r}).exp")
        self.assertGreater(exp, time.time())


    def test_all_cookies_of_a_token_end_and_the_open_ws_too(self):
        token = self.p("login('mehrfach')")
        one, two = self.cookie(token), self.cookie(token)
        ws = Ws(self.port, "/ws/zu", headers=one)
        ws.send("da")
        self.assertIn("da", str(ws.recv()))
        self.assertEqual(http(self.port, "/web/logoutS", method="POST", headers=two).status, 302)
        for head in (one, two):
            self.assertEqual(http(self.port, "/wer", headers=head).json["user"], "")
        self.assertEqual(ws.code(), 1008)

    def test_logout_ends_the_cookie_that_came_with_the_token(self):
        old, new = self.p("login('beides')"), None
        head = self.cookie(old)
        time.sleep(1.1)                                 # anderes Ausstellungsdatum -> anderes Token
        new = self.p("login('beides')")
        self.assertNotEqual(old, new)
        self.assertEqual(http(self.port, "/web/logoutS", method="POST", token=new, headers=head).status, 302)
        self.assertEqual(http(self.port, "/wer", headers=head).json["user"], "")

    def test_files_of_nested_and_oddly_named_sub_apps_keep_their_lock(self):
        self.p.do("""
            for d in ("tief", "privat"):
                (HOME / d).mkdir()
                (HOME / d / f"{d}.txt").write_text("GEHEIM")
            mitte, innen, web = FastTB("Mitte"), FastTB("Innen"), FastTB("Web")
            mitte.auth = web.auth = True
            innen.mount_static("/tief", str(HOME / "tief"))
            mitte.mount_app(innen, "innen", "i")
            app.mount_app(mitte, "mitte", "m")
            web.mount_static("/web/privat", str(HOME / "privat"))
            app.mount_app(web, "web2", "w")
        """)
        for path in ("/tief/tief.txt", "/web/privat/privat.txt"):
            for host in (self.lan, "127.0.0.1"):
                with self.subTest(path=path, host=host):
                    self.assertEqual(http(self.port, path, host=host).status, 401)
            self.assertEqual(http(self.port, path, token=self.admin).status, 200)

    def test_foreign_page_is_seen_without_sec_fetch_site(self):
        head = {**self.cookie(self.admin), "Referer": "http://boese.test/seite"}
        self.assertEqual(http(self.port, "/api/Probe/hallo", headers=head).status, 403)
        head["Referer"] = f"http://{self.lan}:{self.port}/"
        self.assertEqual(http(self.port, "/api/Probe/hallo", headers=head, host=self.lan).status, 200)


class LoadTest(SecurityCase):

    def test_uploads_nobody_wants_leave_nothing_behind(self):
        self.p.do("tempfile.tempdir = str(ORDNER.parent / 'tmp'); os.mkdir(tempfile.tempdir)")
        body = (b'--x\r\nContent-Disposition: form-data; name="datei"; filename="a.bin"\r\n\r\n'
                + b"z" * 300_000 + b"\r\n--x--\r\n")
        head = {"Content-Type": "multipart/form-data; boundary=x"}
        for path, status in (("/gibtsnicht", 404), ("/api/ToolBox/hallo", 401), ("/upload", 200)):
            self.assertEqual(http(self.port, path, data=body, headers=head, host=self.lan).status, status)
        self.until(lambda: self.p("os.listdir(tempfile.tempdir)") == [], what="Ordner leer")

    def test_huge_body_is_refused_while_reading(self):
        with socket.create_connection((self.lan, self.port), timeout=30) as s:
            s.sendall(b"POST /gibtsnicht HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      b"Content-Length: 900000000\r\n\r\n")
            try:
                for _ in range(80):
                    s.sendall(b" " * (1024 * 1024))
            except OSError:
                pass                                    # der Server hat schon aufgelegt
            self.assertIn(b" 413 ", s.recv(200)[:20])

    def test_only_form_data_may_be_huge(self):
        with socket.create_connection((self.lan, self.port), timeout=30) as s:
            s.sendall(b"POST /gibtsnicht HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/x\r\n"
                      b"Content-Length: 900000000\r\n\r\n")
            try:
                for _ in range(80):
                    s.sendall(b" " * (1024 * 1024))
            except OSError:
                pass
            self.assertIn(b" 413 ", s.recv(200)[:20])

    def test_handler_may_send_faster_than_the_client_reads(self):
        self.p.do("""
            @app.websocket("/ws/flut", auth=False)
            class Flut:
                async def on_message(self, payload, conn_id, session, request):
                    for i in range(payload):
                        await tb.ws_send(conn_id, {"i": i, "x": "y" * 900_000})
        """)
        ws = Ws(self.port, "/ws/flut")
        ws.send(80)
        self.assertEqual([ws.recv()["i"] for _ in range(80)], list(range(80)))
        ws.close()

    def test_new_connection_is_not_stuck_when_the_server_was_busy(self):
        """Everything arrives at once on the server loop: nothing was written yet, that is no standstill."""
        self.p.do("""
            @app.websocket("/ws/stau", auth=False)
            class Stau:
                async def on_message(self, payload, conn_id, session, request):
                    import time
                    from toolboxv2.tb_web.ws import hub
                    conn = hub().conns.get(conn_id)
                    conn.loop.call_soon_threadsafe(time.sleep, 1)
                    for i in range(payload):
                        conn.send('{"i": %d, "x": "%s"}' % (i, "y" * 900_000))
        """)
        ws = Ws(self.port, "/ws/stau")
        ws.send(60)
        self.assertEqual([ws.recv()["i"] for _ in range(60)], list(range(60)))
        ws.close()

    def test_wsgi_keeps_an_upload_until_the_stream_has_ended(self):
        self.p.do("""
            @app.post("/zurueck", auth=False)
            def zurueck(request):
                path = request.files["datei"].temp_path
                def lesen():
                    yield open(path, "rb").read()
                return 200, {"Content-Type": "application/octet-stream"}, lesen()
        """)
        self.p.do("""
            import io
            from toolboxv2.tb_web.fasttb_handler import FastTBHandler
            body = (b'--x\\r\\nContent-Disposition: form-data; name="datei"; filename="a.bin"\\r\\n\\r\\n'
                    + b"z" * 300_000 + b"\\r\\n--x--\\r\\n")
            env = {"REQUEST_METHOD": "POST", "PATH_INFO": "/zurueck", "REMOTE_ADDR": "127.0.0.1",
                   "HTTP_HOST": "127.0.0.1", "CONTENT_TYPE": "multipart/form-data; boundary=x",
                   "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body), "QUERY_STRING": ""}
            zurueck_kam = len(b"".join(FastTBHandler(app).as_wsgi_app()(env, lambda *a: None)))
        """)
        self.assertEqual(self.p("zurueck_kam"), 300_000)

    def test_client_that_never_reads_is_dropped(self):
        ws = Ws(self.port, "/ws")
        in_use = "len(app._server._sockets)"
        self.assertEqual(self.p(in_use), 1)
        self.p.do("""
            import asyncio
            async def viel():
                for _ in range(90): await tb.ws_broadcast_all("y" * 1_000_000)
            asyncio.run(viel())
        """, timeout=60)
        self.until(lambda: self.p(in_use) == 0, 40, "Verbindung getrennt")
        ws.close()

    def test_too_many_connections_are_closed(self):
        self.p.do("from toolboxv2.tb_web.ws import hub; hub().conns.max_connections = 2")
        try:
            all_ = [Ws(self.port, "/ws") for _ in range(3)]
            self.assertEqual(all_[2].code(), 1013)
            for ws in all_:
                ws.close()
        finally:
            self.p.do("hub().conns.max_connections = 10000")


class QuietTest(SecurityCase):

    def test_run_belongs_to_who_started_it_over_ws_and_sse(self):
        ws = Ws(self.port, "/ws/nutzer", headers={"Authorization": f"Bearer {self.user}"})
        ws.send({})
        self.assertEqual(ws.recv(), {"user": "id-nutzer"})
        ws.close()
        self.assertIn("id-nutzer", http(self.port, "/strom_nutzer", token=self.user).text)

    def test_nobody_owns_nothing(self):
        self.p.do("app.runs.start('schnell', n=1)")             # ohne Nutzer, etwa aus einem Dienst
        self.assertEqual(self.p("len(app.runs.list(user=''))"), 0)
        self.assertGreater(self.p("len(app.runs.list())"), 0)

    def test_error_text_stays_inside(self):
        self.assertIn("mit Absicht", http(self.port, "/kaputt").text)       # localhost: zum Entwickeln
        far = http(self.port, "/kaputt", host=self.lan)
        self.assertEqual(far.status, 500)
        self.assertNotIn("Absicht", far.text)
        ref = far.json["message"].split("Reference ")[1].split()[0]
        self.assertIn(ref, self.p.stderr())
        self.assertIn("Absicht", http(self.port, "/kaputt", host=self.lan, token=self.admin).text)

    def test_health_and_server_tell_little(self):
        far = http(self.port, "/health", host=self.lan)
        self.assertEqual(set(far.json), {"status", "timestamp"})
        self.assertEqual(far.headers["Server"], "tb_web")

    def test_browser_logs_cannot_pretend(self):
        entries = [{"type": "audit", "action": "USER_DELETE"}, {"message": "a\nERROR gefaelscht", "level": 5}]
        self.assertEqual(http(self.port, "/api/client-logs", data={"logs": entries}).status, 200)
        self.assertNotIn("\nERROR gefaelscht", self.p.stderr())


class AccountDutyTest(SecurityCase):

    def test_without_account_everything_but_the_link_flow_is_closed(self):
        self.p.do("""
            app.require_device_account = True
            tb_web.wire(needs_account=lambda: True)
        """)
        try:
            self.assertEqual(http(self.port, "/frei").status, 403)
            self.assertEqual(http(self.port, "/api/Offen/open_hallo").status, 403)
            self.assertEqual(http(self.port, "/health").status, 200)
            with self.assertRaises(Refused):
                Ws(self.port, "/ws/frei")
        finally:
            self.p.do("app.require_device_account = False")
