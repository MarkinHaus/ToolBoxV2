"""The page is served from disk, the server keeps its code in memory: after an update both can differ."""
import unittest

from toolboxv2.tb_core.localUI import app, hub
from toolboxv2.tests.test_localui.test_ui_more import Browser


class OutdatedTest(Browser):

    def old_server(self, page):
        """Answers like a server from before the compass had a chooser."""
        def compass(route):
            data = route.fetch().json()
            del data["chooser"]
            route.fulfill(json=data)

        def heartbeat(route):
            data = route.fetch().json()
            del data["outdated"]
            route.fulfill(json=data)
        page.route("**/api/local/compass?*", compass)
        page.route("**/api/local/heartbeat", heartbeat)

    def test_page_works_and_says_restart_with_an_older_server(self):
        page = self.page()
        self.assertFalse(page.locator("#outdated").is_visible())
        page.get_by_role("heading", name="Jetzt dran").wait_for()
        self.old_server(page)
        page.reload()
        page.locator("#outdated").wait_for()
        self.assertIn("tb local-ui", page.locator("#outdated").inner_text())
        page.get_by_role("heading", name="Jetzt dran").wait_for()

    def test_a_failed_part_says_why_and_can_be_tried_again(self):
        page = self.page()
        page.route("**/api/local/compass?*", lambda r: r.fulfill(status=500, json={"error": "kaputt"}))
        page.reload()
        box = page.locator(".compass")
        box.get_by_text("kaputt").wait_for()
        page.wait_for_timeout(1500)     # the first redraw after the start is over
        page.unroute("**/api/local/compass?*")
        box.get_by_role("button", name="Nochmal").click()
        page.get_by_role("heading", name="Jetzt dran").wait_for()

    def test_second_start_only_warns_about_an_older_one(self):
        self.assertIsNone(app.outdated_note(self.ui.port))
        self.assertIs(self.ui.get("heartbeat")["outdated"], False)


class LoadedCodeTest(unittest.TestCase):

    def test_replaced_file_is_noticed(self):
        self.assertFalse(hub.outdated())
        name, stamp = next(iter(hub._LOADED.items()))
        hub._LOADED[name] = stamp - 1
        self.addCleanup(hub._LOADED.__setitem__, name, stamp)
        self.assertTrue(hub.outdated())


if __name__ == "__main__":
    unittest.main()
