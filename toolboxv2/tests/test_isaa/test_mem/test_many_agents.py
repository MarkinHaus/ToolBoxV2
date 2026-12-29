"""Viele getrennte Agenten: gemeinsames /global wird einmal eingelesen, offene Dateien bleiben begrenzt."""
import asyncio
import json
import os
import pickle
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from toolboxv2.mods.isaa.base import hybrid_memory as hm
from toolboxv2.mods.isaa.base.Agent import vfs_memory_bridge as bridge
from toolboxv2.mods.isaa.base.Agent.observability import ObservabilityLayer
from toolboxv2.mods.isaa.base.Agent.page.store import Fts, JsonlEvents
from toolboxv2.mods.isaa.base.ai_semantic_memory import AISemanticMemory

DIM = 32


def vector(text):
    v = np.random.default_rng(sum(text.encode())).random(DIM, dtype=np.float32)
    return (v / np.linalg.norm(v)).reshape(1, -1)


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.fresh_process()
        self.addCleanup(self.fresh_process)

    def fresh_process(self):
        """Alles vergessen, was nur im RAM steht."""
        for store in list(hm.HybridMemoryStore._instances.values()):
            if str(store.db_dir).startswith(str(self.dir)):
                store.close()
                del hm.HybridMemoryStore._instances[(str(store.db_dir), store.space)]
        bridge._AGENT_BACKFILL_DONE.clear()

    def store(self, name="s"):
        return hm.HybridMemoryStore(str(self.dir / name), DIM, "default")


class TestGlobalIndexedOnce(Base):
    def memory(self):
        """echter Speicher, gezaehlt werden die Embedding-Aufrufe"""
        m = AISemanticMemory.__new__(AISemanticMemory)
        m.base_path, m.memories, m.embedding_dims = str(self.dir / "mem"), {}, {"m": DIM}
        m.default_config = {"embedding_model": "m", "embedding_dim": DIM}
        self.embedded = []

        async def embed(text):
            self.embedded.append(text)
            await asyncio.sleep(0)
            return vector(text)
        m.get_embeddings = embed
        return m

    def agent(self, memory, name):
        """Sitzung mit der Sicht dieses Agenten auf /global: wer schreibt, kennt andere Zahlen als wer liest"""
        files = {}
        for p in sorted((self.dir / "global").iterdir()):
            st = p.stat()
            files[f"/global/{p.name}"] = SimpleNamespace(
                filename=p.name, local_path=str(p), size_bytes=st.st_size, local_mtime=st.st_mtime,
                updated_at=name, _content=p.read_text(), _content_hash=None, readonly=False, is_dirty=False)
        vfs = SimpleNamespace(files=files, on_change=None)
        ix = bridge.VFSMemoryIndexer(SimpleNamespace(vfs=vfs, _memory=memory, agent_name=name, session_id="s"))
        ix._get_content = lambda p: files[p]._content
        return ix

    def write(self, name, text):
        (self.dir / "global").mkdir(exist_ok=True)
        (self.dir / "global" / name).write_text(text)

    async def test_second_agent_embeds_nothing(self):
        for i in range(5):
            self.write(f"f{i}.md", f"Inhalt {i}")
        m = self.memory()
        await self.agent(m, "a").backfill(show_progress=False)
        self.assertEqual(len(self.embedded), 5)
        await self.agent(m, "b").backfill(show_progress=False)
        self.assertEqual(len(self.embedded), 5)

    async def test_agents_keep_one_list_of_what_is_indexed(self):
        self.write("a.md", "alpha " * 30)
        m = self.memory()
        first, second = self.agent(m, "eins"), self.agent(m, "zwei")
        await first.backfill()
        await second.backfill()
        self.assertEqual([p for i in (first, second) for p in i._hashes if p.startswith("/global")], [])
        self.assertIs(first._known("/global/a.md"), second._known("/global/a.md"))
        self.assertIn("/global/a.md", first._known("/global/a.md"))

    async def test_agents_starting_together_embed_once(self):
        for i in range(5):
            self.write(f"f{i}.md", f"Inhalt {i}")
        m = self.memory()
        await asyncio.gather(*(self.agent(m, f"a{k}").backfill(show_progress=False) for k in range(8)))
        self.assertEqual(sorted(self.embedded), [f"Inhalt {i}" for i in range(5)])

    async def test_writer_and_reader_agree(self):
        self.write("f.md", "Übergröße")
        m = self.memory()
        writer = self.agent(m, "w")
        f = writer.vfs.files["/global/f.md"]
        f.size_bytes, f.local_mtime = len(f._content), 1.0        # Zeichen statt Bytes, Zeit vor dem Schreiben
        await writer._index_path("/global/f.md", session_scoped=True)
        await self.agent(m, "r").backfill(show_progress=False)
        self.assertEqual(self.embedded, ["Übergröße"])

    async def test_changed_file_is_indexed_again(self):
        self.write("f.md", "alt")
        m = self.memory()
        await self.agent(m, "a").backfill(show_progress=False)
        self.write("f.md", "neuer Text")
        await self.agent(m, "b").backfill(show_progress=False)
        self.assertEqual(self.embedded, ["alt", "neuer Text"])
        store = m.get(bridge.GLOBAL_INDEX_SPACE)[0]
        self.assertEqual([r[0] for r in store._exec("SELECT content FROM entries WHERE is_active = 1")], ["neuer Text"])

    async def test_same_content_twice_costs_one_embedding(self):
        self.write("a.md", "gleich")
        self.write("b.md", "gleich")
        m = self.memory()
        for name in "xyz":
            await self.agent(m, name).backfill(show_progress=False)
        self.assertEqual(self.embedded, ["gleich"])

    async def test_restart_embeds_nothing_and_finds_the_right_text(self):
        for i in range(5):
            self.write(f"f{i}.md", f"Inhalt {i}")
        await self.agent(self.memory(), "a").backfill(show_progress=False)
        self.fresh_process()
        m = self.memory()
        await self.agent(m, "a").backfill(show_progress=False)
        self.assertEqual(self.embedded, [])
        store = m.get(bridge.GLOBAL_INDEX_SPACE)[0]
        hits = store.query("zzz", vector("Inhalt 3"), k=1, search_modes=("vector",))
        self.assertEqual([h["content"] for h in hits], ["Inhalt 3"])


class TestVectorsSurvive(Base):
    def vector_hit(self, store, text):
        return [h["content"] for h in store.query("zzz", vector(text), k=1, search_modes=("vector",))]

    def test_new_entries_after_restart_do_not_shift_the_others(self):
        s = self.store()
        for t in ("eins", "zwei", "drei"):
            s.add(t, vector(t))
        s.save()
        self.fresh_process()
        s = self.store()
        s.add("vier", vector("vier"))
        for t in ("eins", "zwei", "drei", "vier"):
            self.assertEqual(self.vector_hit(s, t), [t])

    def test_vectors_of_an_old_database_are_taken_over(self):
        s = self.store()
        for t in ("eins", "zwei"):
            s.add(t, vector(t))
        s.save()
        s._exec("ALTER TABLE entries DROP COLUMN embedding")       # so sieht eine alte Datenbank aus
        self.fresh_process()
        s = self.store()
        self.assertEqual(self.vector_hit(s, "zwei"), ["zwei"])
        self.assertEqual(s._exec("SELECT COUNT(*) FROM entries WHERE embedding IS NULL").fetchone()[0], 0)

    def test_zip_and_old_pickle_load(self):
        s = self.store()
        s.add("eins", vector("eins"))
        zipped = s.save_to_bytes()
        s._exec("ALTER TABLE entries DROP COLUMN embedding")
        dump = "\n".join(line for line in s._get_conn().iterdump() if line.startswith('INSERT INTO "entries" '))
        old = pickle.dumps({"version": 2, "sql_dump": dump, "faiss_bytes": s._faiss.save(), "id_map": s._id_map,
                            "idx_map": s._idx_map, "next_idx": 1, "dim": DIM, "space": "default"})
        for i, data in enumerate((zipped, old)):
            t = self.store(f"t{i}")
            t.load(data)
            self.assertEqual(self.vector_hit(t, "eins"), ["eins"])


class TestOpenFiles(Base):
    def test_connections_are_bounded_and_reopen(self):
        with mock.patch.object(hm, "_MAX_OPEN_CONNS", 4):
            stores = [self.store(f"s{i}") for i in range(20)]
            for i, s in enumerate(stores):
                s.add(f"t{i}", vector(f"t{i}"))
            self.assertLessEqual(sum(getattr(s._local, "conn", None) is not None for s in stores), 4)
            for i, s in enumerate(stores):
                self.assertEqual(s._exec("SELECT content FROM entries").fetchone()[0], f"t{i}")

    def test_open_transaction_is_not_closed(self):
        with mock.patch.object(hm, "_MAX_OPEN_CONNS", 2):
            first = self.store("first")
            with first._tx() as conn:
                conn.execute("UPDATE entries SET version = 1")
                for i in range(6):
                    self.store(f"s{i}")._exec("SELECT 1")
                conn.execute("UPDATE entries SET version = 2")

    def test_threads_do_not_touch_each_other(self):
        errors = []
        with mock.patch.object(hm, "_MAX_OPEN_CONNS", 2):
            stores = [self.store(f"s{i}") for i in range(6)]

            def work(k):
                try:
                    for i in range(60):
                        stores[(i + k) % 6].add(f"{k}-{i}", vector(f"{k}-{i}"))
                except Exception as e:
                    errors.append(e)
                finally:
                    for s in stores:
                        s.close()
            threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(errors, [])
        self.assertEqual(sum(s._exec("SELECT COUNT(*) FROM entries").fetchone()[0] for s in stores), 240)

    @unittest.skipUnless(os.path.isdir("/proc/self/fd"), "nur Linux")
    def test_running_agent_holds_no_log_file_open(self):
        before = len(os.listdir("/proc/self/fd"))
        layers = [ObservabilityLayer(f"a{i}", str(self.dir / f"o{i}")) for i in range(30)]

        async def run(i, obs):                              # je Lauf eigener Kontext
            obs.begin_run(f"r{i}", "q", "s")
            obs.begin_step(1)
            obs.end_step()

        async def main():
            await asyncio.gather(*(run(i, o) for i, o in enumerate(layers)))
        asyncio.run(main())
        self.assertLess(len(os.listdir("/proc/self/fd")) - before, 5)
        self.assertEqual(len(layers[3].get_resumable_run("r3")[0].steps), 1)

    @unittest.skipUnless(os.path.isdir("/proc/self/fd"), "nur Linux")
    def test_page_index_and_events_hold_no_file_open(self):
        before = len(os.listdir("/proc/self/fd"))
        indexes = [Fts(self.dir / f"i{i}.db") for i in range(20)]
        events = [JsonlEvents(self.dir / f"e{i}.jsonl") for i in range(20)]
        for i, (ix, ev) in enumerate(zip(indexes, events)):
            ix.add("k", f"wort{i}")
            ev("start", n=i)
            ev("run_end")
            ev("danach")
        self.assertLess(len(os.listdir("/proc/self/fd")) - before, 3)
        self.assertEqual(indexes[7].search("wort7"), [("k", "wort7")])
        indexes[7].delete_prefix("k")
        self.assertEqual(indexes[7].search("wort7"), [])
        events[7].close()
        types = [json.loads(line)["type"] for line in (self.dir / "e7.jsonl").read_text().splitlines()]
        self.assertEqual(types, ["start", "run_end", "danach"])


if __name__ == "__main__":
    unittest.main()
