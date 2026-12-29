"""Protokoll und VFS-Aenderungsliste: alles auf Disk, konstanter Speicher (Specs E2-E5, E21)."""
import asyncio
import glob
import json
import os
import shutil
import tempfile
import tracemalloc
import unittest

from toolboxv2.mods.isaa.base.Agent.observability import ObservabilityLayer
from toolboxv2.mods.isaa.base.Agent.vfs_v2 import VirtualFileSystemV2


def message(i):
    return {"role": "user", "content": f"Nachricht {i} " + "x" * 1500}


class ObsBase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.obs = ObservabilityLayer("a", self.dir)

    def step(self, obs, i, window=20, ctx=None):
        """ein Schritt mit den letzten `window` Nachrichten und wechselnder letzter System-Nachricht"""
        obs.begin_step(i)
        msgs = [{"role": "system", "content": "S" * 3000}, *[message(k) for k in range(max(0, i - window), i)],
                {"role": "system", "content": f"dynamisch {i}"}]
        obs.record_llm_start("m", msgs)
        obs.record_llm_end(10, 5, output_text=f"Antwort {i}")
        obs.record_tool_start("t", f"args {i}", "c")
        obs.record_tool_end("t", f"ergebnis {i} " + "y" * 1500, call_id="c")
        obs.record_vfs_delta("/f", "write", delta_dict={"path": "/f", "action": "write", "index": i, "step_id": i,
                                                        "before_content": f"v{i - 1}", "after_content": f"v{i}",
                                                        "lines_added": 1, "lines_removed": 1})
        obs.end_step(ctx)
        return msgs

    def run_steps(self, n, rid="r", ctx=None, start=1):
        self.obs.begin_run(rid, "q", "s")
        return [self.step(self.obs, i, ctx=ctx and ctx(i)) for i in range(start, start + n)]


class TestObsMemory(ObsBase):
    def growth(self, a, b):
        """Zuwachs an Python-Speicher zwischen Schritt a und b eines Laufs"""
        self.run_steps(a)
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        for i in range(a + 1, b + 1):
            self.step(self.obs, i)
        return tracemalloc.get_traced_memory()[0]

    def test_ram_does_not_grow_with_steps(self):
        per_step = self.growth(50, 450) / 400
        self.assertLess(per_step, 1200, f"{per_step:.0f} Byte je Schritt")      # vorher ~40.000

    def test_disk_grows_linearly(self):
        def size(n, rid):
            self.run_steps(n, rid)
            return sum(os.path.getsize(p) for p in glob.glob(f"{self.dir}/live_{rid}*"))
        self.assertLess(size(200, "b") / size(100, "a"), 2.5)

    def test_growing_prompt_stays_linear_on_disk(self):
        def size(n, rid):
            self.obs.begin_run(rid, "q")
            for i in range(1, n + 1):
                self.step(self.obs, i, window=10 ** 6)
            return os.path.getsize(f"{self.dir}/live_{rid}.jsonl")
        self.assertLess(size(120, "b") / size(60, "a"), 2.5)                       # quadratisch waere ~4


class TestObsComplete(ObsBase):
    """Nichts geht verloren: geladen kommt jeder Schritt vollstaendig zurueck."""

    def check(self, steps, sent):
        self.assertEqual(len(steps), len(sent))
        for i, (s, msgs) in enumerate(zip(steps, sent), 1):
            self.assertEqual([m["content"] for m in s.llm.input_messages], [m["content"] for m in msgs])
            self.assertEqual(s.llm.output_text, f"Antwort {i}")
            self.assertTrue(s.tool_calls[0].result_summary.startswith(f"ergebnis {i} "))
            self.assertEqual(s.vfs_deltas[0]["before_content"], f"v{i - 1}")

    def test_finished_run_loads_every_step(self):
        sent = self.run_steps(30)
        self.obs.end_run(True, "fertig")
        run = self.obs.get_run("r")
        self.check(run.steps, sent)
        self.assertEqual((run.total_iterations, run.tool_call_count, run.total_tokens_in), (30, 30, 300))
        self.assertEqual(run.files_modified["/f"]["actions"], ["write"] * 30)
        self.assertFalse(glob.glob(f"{self.dir}/live_r*"))

    def test_run_without_prompts_has_everything_else(self):
        """Die Auswertung am Laufende braucht keine Prompts; geladen kosteten sie hunderte MB."""
        self.run_steps(12)
        self.obs.end_run(True, "fertig")
        full, lean = self.obs.get_run("r").to_dict(), self.obs.get_run("r", prompts=False).to_dict()
        for s in full["steps"]:
            self.assertTrue(s["llm"].pop("input_messages"))
        for s in lean["steps"]:
            self.assertFalse(s["llm"].pop("input_messages", None))
        self.assertEqual(full, lean)

    def test_run_without_prompts_reads_other_layouts(self):
        self.run_steps(3)
        self.obs.end_run(True, "fertig")
        with open(f"{self.dir}/run_r.json", encoding="utf-8") as f:
            d = json.load(f)
        with open(f"{self.dir}/run_r.json", "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)                       # so schrieb die alte Version
        self.assertEqual(len(self.obs.get_run("r", prompts=False).steps), 3)

    def test_raw_run_file_keeps_its_format(self):
        """Dreamer, Orchestrator und fremde Leser oeffnen run_*.json direkt."""
        self.run_steps(12)
        self.obs.end_run(True, "fertig")
        with open(f"{self.dir}/run_r.json", encoding="utf-8") as f:
            d = json.load(f)
        self.assertEqual(len(d["steps"]), 12)
        self.assertEqual(d["total_iterations"], 12)
        self.assertEqual(d["steps"][5]["tool_calls"][0]["name"], "t")

    def test_interrupted_run_and_snapshot(self):
        sent = self.run_steps(23, ctx=lambda i: {"n": i} if i % 5 == 0 else None)
        run, snap = ObservabilityLayer("a", self.dir).get_resumable_run("r")
        self.check(run.steps, sent)
        self.assertEqual(snap, {"n": 20})
        info = ObservabilityLayer("a", self.dir).get_interrupted_runs()[0]
        self.assertEqual((info["step_count"], info["last_step_id"], info["has_snapshot"]), (23, 23, True))

    def test_resume_continues_the_same_run(self):
        first = self.run_steps(12)
        self.obs = ObservabilityLayer("a", self.dir)
        self.obs.begin_run("r", "q", is_resume=True)
        more = [self.step(self.obs, i) for i in range(13, 25)]
        self.obs.end_run(True, "fertig")
        steps = [s for s in self.obs.get_run("r").steps if not s.is_resume_point]
        self.check(steps, first + more)
        self.assertEqual(self.obs.get_run("r").total_tokens_in, 240)

    def test_old_files_stay_readable(self):
        old = {"step_id": 1, "t_start": 0, "t_end": 1, "duration_s": 1, "tool_calls": [], "vfs_deltas": [],
               "compression": None, "llm": {"model": "m", "input_messages": [message(1)], "output_text": "alt"},
               "ctx_snapshot": {"alt": 1}}
        with open(f"{self.dir}/live_x.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps(old) + "\n")
        run, snap = self.obs.get_resumable_run("x")
        self.assertEqual((run.steps[0].llm.input_messages[0], snap), (message(1), {"alt": 1}))

    def test_mock_export_uses_exact_assistant_messages(self):
        self.obs.begin_run("r", "q")
        hist = [{"role": "user", "content": "q"}]
        for i in range(1, 12):
            self.obs.begin_step(i)
            self.obs.record_llm_start("m", list(hist))
            self.obs.record_llm_end(1, 1, output_text="")
            self.obs.end_step()
            hist.append({"role": "assistant", "content": f"exakt {i}"})
        self.assertEqual([m["content"] for m in self.obs.export_mock_messages("r")][:10],
                         [f"exakt {i}" for i in range(1, 11)])

    def test_viewer_shows_messages_of_all_steps(self):
        from toolboxv2.mods.isaa.extras.obs_viewer import generate_viewer
        self.run_steps(12)
        self.obs.end_run(True, "fertig")
        self.run_steps(12, "offen")
        out = os.path.join(self.dir, "v.html")
        generate_viewer(obs_dir=self.dir, agent_name="a", output=out)
        with open(out, encoding="utf-8") as f:
            html = f.read()
        self.assertNotIn("input_refs", html)

    def test_parallel_runs_do_not_delete_each_other(self):
        async def one(rid):
            self.obs.begin_run(rid, "q")
            for i in range(1, 11):
                self.step(self.obs, i)
                await asyncio.sleep(0)
            n = len(self.obs.get_resumable_run(rid)[0].steps)
            self.obs.end_run(True, "x")
            return n

        async def main():
            return await asyncio.gather(*(asyncio.create_task(one(f"p{i}")) for i in range(8)))
        self.assertEqual(asyncio.run(main()), [10] * 8)


class TestVfsChangeLog(unittest.TestCase):
    def test_old_contents_leave_ram_but_revert_reaches_the_first_step(self):
        vfs = VirtualFileSystemV2("s", "a")
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        for i in range(400):
            vfs._current_step_id = i
            vfs.write("/a.txt", f"{i} " + "x" * 20_000)
        self.assertLess(tracemalloc.get_traced_memory()[0], 4_000_000)                # vorher ~8 MB und mehr
        log = vfs.get_change_log(path="/a.txt")
        self.assertEqual(len(log), 400)
        self.assertTrue(log[1]["before_content"].startswith("0 "))
        self.assertTrue(vfs.revert_file("/a.txt", to_step=1)["success"])
        self.assertTrue(vfs.read("/a.txt")["content"].startswith("0 "))


class TestTreeBudget(unittest.TestCase):
    def test_budget_never_changes_what_is_sent(self):
        from toolboxv2.mods.isaa.base.Agent.execution_engine import clip_to_lines
        vfs = VirtualFileSystemV2("s", "a")
        for d in range(60):
            vfs.mkdir(f"/d{d}")
            for f in range(5):
                vfs.write(f"/d{d}/f{f}.txt", "x")
        full = vfs.build_context_string(exclude={"/vfs_guide.md"})
        for cap in (10, 500, 3000, len(full) - 1, len(full), len(full) + 1):
            part = vfs.build_context_string(exclude={"/vfs_guide.md"}, max_chars=cap)
            self.assertEqual(clip_to_lines(part, cap, "x"), clip_to_lines(full, cap, "x"), cap)
        small = vfs.build_context_string(exclude={"/vfs_guide.md"}, max_chars=500)
        self.assertLess(len(small), len(full) / 2)


if __name__ == "__main__":
    unittest.main()
