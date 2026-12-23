"""tb_data Phase 10 (Validierung im Betrieb): Fehler, die erst echte Prozesse gezeigt haben.

B1 Einmal-Codes: derselbe Code, gleichzeitig eingelöst, gibt genau einen Login.
B2 Eine zweite Instanz (`tb -n debug`) lenkt die Speicher einer laufenden Instanz nicht um.
B3 Mods, die noch auf Mod DB laufen, rufen keine mit P9 gelöschte API (`mode`, `edit_cli`).
"""
import textwrap

from ._base import UmstellungCase

RACE = """
import asyncio, threading, time
from toolboxv2.mods.CloudM.auth import db_helpers as db, state, api_magic_link as ml
from toolboxv2.mods.CloudM.auth.user_store import _save_user
from toolboxv2.mods.CloudM.auth.models import UserData
asyncio.run(_save_user(app, UserData(user_id="usr_b1", email="b1@example.org", username="b1")))

def race(make, use, rounds=25, threads=8):
    '''-> how often each one-time key was accepted (wants all 1)'''
    hits = []
    for i in range(rounds):
        key = make(i)
        gate, ok = threading.Barrier(threads), []
        def one():
            gate.wait()
            if use(key):
                ok.append(1)
        ts = [threading.Thread(target=one) for _ in range(threads)]
        [t.start() for t in ts]; [t.join() for t in ts]
        hits.append(len(ok))
    return sorted(set(hits))
"""


class OneTimeCodeTest(UmstellungCase):

    def race(self, make, use):
        return self.app_py(RACE + textwrap.dedent(f"""
            def make(i):
                {make}
            def use(key):
                {use}
            out = race(make, use)
        """))

    def test_device_invite_gives_one_login(self):
        self.assertEqual(self.race(
            'db.put(app, f"AUTH_DEVICE_INVITE::{i}", {"user_id": "usr_b1", "created_at": time.time()}); return str(i)',
            'return not asyncio.run(ml.verify_device_invite(app, code=key)).is_error()'), [1])

    def test_magic_link_gives_one_login(self):
        self.assertEqual(self.race(
            'db.put(app, f"AUTH_MAGIC_LINK::{i}", {"email": "b1@example.org", "created_at": time.time()}); return str(i)',
            'return not asyncio.run(ml.verify_magic_link(app, token=key)).is_error()'), [1])

    def test_oauth_state_is_accepted_once(self):
        self.assertEqual(self.race(
            'return asyncio.run(state._store_oauth_state(app, "discord"))',
            'return asyncio.run(state._validate_and_consume_state(app, key, "discord"))[0]'), [1])

    def test_passkey_challenge_is_accepted_once(self):
        self.assertEqual(self.race(
            'asyncio.run(state._store_challenge(app, f"c{i}", {"type": "authentication"})); return f"c{i}"',
            'return asyncio.run(state._validate_and_consume_challenge(app, key, "authentication")) is not None'), [1])


class SecondInstanceTest(UmstellungCase):

    def test_running_app_keeps_its_store(self):
        """`tb -n debug` writes last-app-prefix.txt while the first app is running."""
        out = self.app_py("""
            import asyncio
            from toolboxv2 import FileHandler
            from toolboxv2.tb_manifest import data_root
            from toolboxv2.utils.system.session import Session
            from toolboxv2.mods.CloudM import LogInSystem as li
            from toolboxv2.utils.extras.db.scoped_storage import _LocalBlobs
            fh = lambda: FileHandler("a.config", name="p10")
            h = fh(); h.set("k", "v1"); h.save()
            Session("p10user")._save_session_token("tok")
            asyncio.run(li._save_cli_token(app, "p10user", {"access_token": "t2"}))
            _LocalBlobs().put("a", b"x")
            (data_root() / "last-app-prefix.txt").write_text("debug")
            out = [fh().load().get("k"), bool(Session("p10user")._load_session_token()),
                   li._find_cli_session(app) is not None, _LocalBlobs().exists("a"),
                   sorted(p.parent.name == app.id for p in data_root().glob("*/tb_data.db"))]
        """)
        self.assertEqual(out, ["v1", True, True, True, [True]])


class RemovedDbApiTest(UmstellungCase):

    def test_canvas_sessions_survive_restart(self):
        body = 'canvas = app.get_mod("Canvas")\n'
        self.app_py(body + 'canvas.db_mod.set("canvas_p10", "{}")')
        self.assertEqual(self.app_py(body + 'out = canvas.db_mod.get("canvas_p10").get()'), ["{}"])

    def test_clear_db_empties_the_mod_db_namespaces(self):
        out = self.app_py("""
            from types import SimpleNamespace
            from toolboxv2.mods.CloudM.extras import clear_db
            db = app.get_mod("DB")
            db.set("misc::a", "1"); db.set("AUTH_USER::x", "2")
            r = clear_db(SimpleNamespace(app=app, spec="app", print=print), do_root=True)
            out = [r, db.get("all-k").is_error()]
        """)
        self.assertEqual(out, [True, True])
