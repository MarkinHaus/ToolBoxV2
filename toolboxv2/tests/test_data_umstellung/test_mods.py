"""tb_data Phase 9 Schritt 3 (§14): interne Mods auf tb_data direkt.

Handprüfung je Mod: über die Mod-Funktion schreiben, neuer Prozess liest es, Wert verschlüsselt
im Namensraum nach §17 P1; migrierte Altwerte (MiniDictDB, Format des Altcodes) werden gefunden.
"""
import json
import textwrap

from ._base import UmstellungCase

SPEC = {"container_id": "cm-7f3a9b2c1d4e5f", "container_name": "u_cli", "container_type": "cli_v4",
        "user_id": "usr_c1", "port": 47911, "internal_port": 8080, "image": "img:geheim",
        "volume_name": "vol_c1", "status": "running", "created_at": 1.0, "last_heartbeat": 0.0,
        "restart_count": 0, "env": {}, "ssh_port": 22001}


class ContainerManagerTest(UmstellungCase):

    def cm(self, body):
        return self.app_py("import asyncio\nimport toolboxv2.mods.ContainerManager as cm\n"
                           + textwrap.dedent(body))

    def test_container_and_ports_survive_restart_encrypted(self):
        self.cm(f"""
            spec = cm.ContainerSpec.from_dict({SPEC!r})
            asyncio.run(cm.db_set_container(app, spec))
            asyncio.run(cm.db_add_user_container(app, "usr_c1", spec.container_id))
            out = asyncio.run(cm.db_allocate_port(app))
        """)
        self.assertEqual(self.stored("containermanager", "CONTAINER::cm-7f3a9b2c1d4e5f")["port"], 47911)
        self.assertEqual(self.stored("containermanager", "CONTAINER_USER::usr_c1"), ["cm-7f3a9b2c1d4e5f"])
        self.assert_not_plain("img:geheim", "47911")
        out = self.cm("""
            spec, cid = asyncio.run(cm.db_resolve_container(app, "cm-7f3a9b2c"))
            out = [spec.port, cid, asyncio.run(cm.db_get_user_containers(app, "usr_c1")),
                   asyncio.run(cm.db_get_port_pool(app))]
        """)
        self.assertEqual(out[:3], [47911, "cm-7f3a9b2c1d4e5f", ["cm-7f3a9b2c1d4e5f"]])
        self.assertEqual(len(out[3]), 1)

    def test_migrated_container_is_found(self):
        self.install_legacy_and_migrate({"CONTAINER::cm-7f3a9b2c1d4e5f": json.dumps(SPEC),
                                         "CONTAINER_PORT_POOL": json.dumps([9001])})
        out = self.cm("""
            spec = asyncio.run(cm.db_get_container(app, "cm-7f3a9b2c1d4e5f"))
            out = [spec and spec.port, asyncio.run(cm.db_get_port_pool(app))]
        """)
        self.assertEqual(out, [47911, [9001]])


ADMIN_PRE = """
import asyncio
from types import SimpleNamespace
import importlib
ad = importlib.import_module("toolboxv2.mods.CloudM.AdminDashboard")

async def _admin(app, request):          # Anmeldung ist nicht Gegenstand dieses Tests
    return SimpleNamespace(uid="root_uid", user_id="root_uid", username="root", level=-1)
ad._is_admin = _admin
run = lambda f, **kw: asyncio.run(f(app, request=None, **kw))
"""


class AdminDashboardTest(UmstellungCase):
    """cloudm.dashboard (Warteliste) und cloudm.auth (Nutzer) über die Admin-API."""

    def ad(self, body):
        return self.app_py(ADMIN_PRE + textwrap.dedent(body))

    def test_user_update_and_waitlist_survive_restart_encrypted(self):
        user = {"user_id": "usr_a1", "username": "anna", "email": "anna@geheim.example", "level": 1}
        self.install_legacy_and_migrate({"AUTH_USER::usr_a1": json.dumps(user),
                                         "email_waiting_list": json.dumps(["w1@geheim.example",
                                                                           "w2@geheim.example"])})
        self.ad("""
            assert run(ad.update_user_admin, data={"uid": "usr_a1", "level": 5}).is_ok()
            assert run(ad.remove_from_waiting_list_admin, data={"email": "w1@geheim.example"}).is_ok()
        """)
        self.assertEqual(self.stored("cloudm.auth", "AUTH_USER::usr_a1")["level"], 5)
        self.assertEqual(self.stored("cloudm.dashboard", "email_waiting_list"), ["w2@geheim.example"])
        self.assert_not_plain("anna@geheim.example", "w2@geheim.example")
        out = self.ad("""
            users = run(ad.list_users_admin).get()
            out = [[(u["uid"], u["level"]) for u in users if u["uid"] == "usr_a1"],
                   run(ad.get_waiting_list_users_admin).get()]
        """)
        self.assertEqual(out, [[["usr_a1", 5]], ["w2@geheim.example"]])

    def test_migrated_users_and_waitlist_are_found(self):
        # Altformat: Nutzer als str(dict) (pre_function), Warteliste aus append_on_set (Fixtures)
        self.install_legacy_and_migrate({"AUTH_USER::usr_b2": str({"user_id": "usr_b2",
                                                                    "username": "bert"})})
        out = self.ad("""
            out = [sorted(u["uid"] for u in run(ad.list_users_admin).get()),
                   run(ad.get_waiting_list_users_admin).get()]
        """)
        self.assertIn("usr_b2", out[0])
        self.assertEqual(out[1], ["a@example.org", "b@example.org"])

    def test_delete_user_removes_indexes(self):
        user = {"user_id": "usr_d3", "username": "dora", "email": "d@x.example",
                "oauth_providers": {"discord": {"provider_id": "42"}}}
        self.install_legacy_and_migrate({"AUTH_USER::usr_d3": json.dumps(user),
                                         "AUTH_USER_EMAIL::d@x.example": json.dumps("usr_d3"),
                                         "AUTH_USER_PROVIDER::discord::42": json.dumps("usr_d3")})
        self.ad("""assert run(ad.delete_user_admin, data={"uid": "usr_d3"}).is_ok()""")
        left = self.keys("cloudm.auth", "AUTH_USER")
        self.assertEqual([k for k in left if "usr_d3" in k or "d@x" in k or "::42" in k], [])
        self.assertIn("AUTH_USER::alice", left)            # Fixture-Nutzer unberührt
