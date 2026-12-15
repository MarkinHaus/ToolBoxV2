"""specs.md §5 remote > cache > local and §6 remote instance contract.

The remote master is a real HTTP server on a free local port (RemoteServer);
nothing inside tb_manifest is replaced.
"""
import json
import unittest

import yaml

import toolboxv2.tb_manifest as tm

from ._helpers import HomeCase, RemoteServer, closed_port_url, elapsed

REMOTE_DOC = """
app:
  name: REMOTE
remote:
  url: "http://evil.invalid/manifest"
  access_code: "stolen"
"""


class RemoteCase(HomeCase):

    def serve(self, body=REMOTE_DOC, **kw) -> RemoteServer:
        server = RemoteServer(body, **kw).start()
        self.addCleanup(server.stop)
        return server

    def local(self, url: str, code: str = "c0de", timeout_s: int = 5, extra: str = ""):
        self.write_manifest(
            f'app: {{name: LOCAL}}\n'
            f'remote: {{url: "{url}", access_code: "{code}", timeout_s: {timeout_s}}}\n'
            + extra)


class FetchTest(RemoteCase):

    def test_remote_is_delivered_and_cached(self):
        server = self.serve()
        self.local(server.url)
        m = tm.get_manifest(reload=True)
        self.assertEqual(m.app.name, "REMOTE")
        gets = [r for r in server.requests if r["method"] == "GET"]
        self.assertEqual(len(gets), 1)
        self.assertEqual(gets[0]["headers"].get("X-Access-Code"), "c0de")
        cache = self.home / "manifest.cache.yaml"
        self.assertTrue(cache.is_file())
        self.assertEqual(yaml.safe_load(cache.read_text(encoding="utf-8"))["app"]["name"], "REMOTE")

    def test_local_remote_block_wins(self):
        server = self.serve()
        self.local(server.url)
        m = tm.get_manifest(reload=True)
        self.assertEqual(m.remote.url, server.url)
        self.assertEqual(m.remote.access_code, "c0de")

    def test_json_body_is_accepted(self):
        server = self.serve(json.dumps({"app": {"name": "JSONREMOTE"}}),
                            content_type="application/json")
        self.local(server.url)
        self.assertEqual(tm.get_manifest(reload=True).app.name, "JSONREMOTE")

    def test_empty_url_means_local_master(self):
        server = self.serve()
        self.local("")
        self.assertEqual(tm.get_manifest(reload=True).app.name, "LOCAL")
        self.assertEqual(server.requests, [])

    def test_invalid_remote_raises_and_is_not_cached(self):
        server = self.serve("app: {log_level: NOPE}\n")
        self.local(server.url)
        with self.assertRaises(tm.ManifestValidationError):
            tm.get_manifest(reload=True)
        self.assertFalse((self.home / "manifest.cache.yaml").exists())


class FallbackTest(RemoteCase):

    def test_unreachable_uses_cache(self):
        server = self.serve()
        self.local(server.url)
        self.assertEqual(tm.get_manifest(reload=True).app.name, "REMOTE")
        server.stop()
        self.assertEqual(tm.get_manifest(reload=True).app.name, "REMOTE")

    def test_unreachable_without_cache_raises_with_url(self):
        url = closed_port_url()
        self.local(url)
        with self.assertRaises(tm.RemoteUnavailable) as ctx:
            tm.get_manifest(reload=True)
        self.assertIn(url, str(ctx.exception))

    def test_timeout_is_respected(self):
        server = self.serve(delay=4.0)
        self.local(server.url, timeout_s=1)
        err, seconds = elapsed(lambda: tm.get_manifest(reload=True))
        self.assertIsInstance(err, tm.RemoteUnavailable)
        self.assertLess(seconds, 3.0)


class InstanceContractTest(RemoteCase):

    def test_register_posts_contract(self):
        server = self.serve()
        self.local(server.url)
        tm.register_instance("main-pc", "192.168.0.44:9000", "leader")
        posts = [r for r in server.requests if r["method"] == "POST"]
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["path"], "/manifest/instances")
        self.assertEqual(posts[0]["headers"].get("X-Access-Code"), "c0de")
        self.assertEqual(json.loads(posts[0]["body"]),
                         {"id": "main-pc", "com_address": "192.168.0.44:9000", "role": "leader"})

    def test_heartbeat_posts_again(self):
        server = self.serve()
        self.local(server.url)
        tm.register_instance("pc2", "10.0.0.2:1", "follower")
        tm.heartbeat("pc2")
        posts = [r for r in server.requests if r["method"] == "POST"]
        self.assertEqual(len(posts), 2)
        self.assertEqual(json.loads(posts[1]["body"])["id"], "pc2")

    def test_unregister_deletes(self):
        server = self.serve()
        self.local(server.url)
        tm.register_instance("pc2", "10.0.0.2:1", "follower")
        tm.unregister_instance("pc2")
        deletes = [r for r in server.requests if r["method"] == "DELETE"]
        self.assertEqual([d["path"] for d in deletes], ["/manifest/instances/pc2"])
        self.assertEqual(deletes[0]["headers"].get("X-Access-Code"), "c0de")
        self.assertEqual(server.instances, {})

    def test_unreachable_remote_register_raises(self):
        self.local(closed_port_url())
        with self.assertRaises(tm.RemoteUnavailable):
            tm.register_instance("pc2", "10.0.0.2:1", "follower")


if __name__ == "__main__":
    unittest.main()
