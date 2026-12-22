"""tb_data E45: Mod DB is a thin adapter on tb_data (same API, LC return values).

Handprüfung: über `TBEF.DB.*` schreiben, App beenden, neue App lesen lassen; die Werte liegen
verschlüsselt in tb_data im Namensraum nach §17 P1 (Rest legacy.db); was `tb data migrate`
aus den Altdateien holte, liefert `TBEF.DB.GET` unverändert.
"""
from ._base import UmstellungCase


class DbAdapterTest(UmstellungCase):

    def test_set_lands_encrypted_in_router_namespace_and_survives_restart(self):
        self.app_py("""
            for k, v in (("AUTH_USER::zed", '{"name": "zed-geheim-1"}'),
                         ("CONTAINER::c9", '{"port": 47111}'),
                         ("Kurse::k9", "kurs-geheim-2")):
                r = app.run_any(TBEF.DB.SET, query=k, data=v, get_results=True)
                assert not r.is_error(), r.print(show=False)
            app.exit()
        """)
        self.assertEqual(self.stored("cloudm.auth", "AUTH_USER::zed"), '{"name": "zed-geheim-1"}')
        self.assertEqual(self.stored("containermanager", "CONTAINER::c9"), '{"port": 47111}')
        self.assertEqual(self.stored("legacy.db", "Kurse::k9"), "kurs-geheim-2")
        self.assert_not_plain("zed-geheim-1", "47111", "kurs-geheim-2")
        self.assertFalse((self.home / ".data" / self.app_id / "MiniDictDB.json").exists())

        out = self.app_py("""
            g = lambda q: app.run_any(TBEF.DB.GET, query=q, get_results=True)
            out = {"exact": g("AUTH_USER::zed").get(), "missing": g("nope").is_error(),
                   "keys": sorted(g("all-k").get()),
                   "exists": app.run_any(TBEF.DB.IF_EXIST, query="CONTAINER::c9", get_results=True).get(),
                   "exists_star": app.run_any(TBEF.DB.IF_EXIST, query="CONTAINER*", get_results=True).get()}
        """)
        self.assertEqual(out["exact"], ['{"name": "zed-geheim-1"}'])
        self.assertTrue(out["missing"])
        self.assertEqual(out["keys"], ["AUTH_USER::zed", "CONTAINER::c9", "Kurse::k9"])
        self.assertEqual((out["exists"], out["exists_star"]), (1, 1))

    def test_prefix_append_delete_like_lc(self):
        out = self.app_py("""
            r = lambda c, **kw: app.run_any(c, get_results=True, **kw)
            r(TBEF.DB.SET, query="USER::a::x", data="1")
            r(TBEF.DB.SET, query="USER::a::y", data="2")
            first = r(TBEF.DB.APPEND_ON_SET, query="email_waiting_list", data=["a@x.org"])
            second = r(TBEF.DB.APPEND_ON_SET, query="email_waiting_list", data=["b@x.org"])
            dup = r(TBEF.DB.APPEND_ON_SET, query="email_waiting_list", data=["a@x.org"])
            out = {"prefix": r(TBEF.DB.GET, query="USER::a::*").get(),
                   "append": [first.is_error(), second.is_error(), dup.is_error()],
                   "list": r(TBEF.DB.GET, query="email_waiting_list").get(),
                   "del": r(TBEF.DB.DELETE, query="USER::a::x").is_error(),
                   "del_missing": r(TBEF.DB.DELETE, query="USER::a::x").is_error(),
                   "del_match": r(TBEF.DB.DELETE, query="USER::a::", matching=True).is_error(),
                   "after": r(TBEF.DB.GET, query="USER::a::*").is_error()}
        """)
        self.assertEqual(out["prefix"], ["1", "2"])
        self.assertEqual(out["append"], [False, False, True])
        self.assertEqual(out["list"], [["a@x.org", "b@x.org"]])
        self.assertEqual((out["del"], out["del_missing"], out["del_match"], out["after"]),
                         (False, True, False, True))
        self.assertEqual(self.stored("cloudm.dashboard", "email_waiting_list"),
                         ["a@x.org", "b@x.org"])

    def test_migrated_values_are_found_by_db_get(self):
        exp = self.install_legacy_and_migrate()
        wanted = {**exp["minidict"], **exp["cb"]}
        out = self.app_py(f"""
            out = {{k: app.run_any(TBEF.DB.GET, query=k, get_results=True).get()
                   for k in {sorted(wanted)!r}}}
        """)
        for k, v in wanted.items():
            self.assertEqual(out[k][0], v, k)
