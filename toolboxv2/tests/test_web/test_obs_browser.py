"""What one sees in the OBS page while agents run (tb_web_push/specs.md §4, T5 and T7). Tier online: needs a real browser.

Browser: `python -m playwright install chromium` or PW_CHROMIUM=<path of the program>.
"""
import os

from toolboxv2.tests.test_web.obs_util import ObsCase


class ObsPageTest(ObsCase):

    def page(self):
        from playwright.sync_api import sync_playwright
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        b = pw.chromium.launch(executable_path=os.getenv("PW_CHROMIUM") or None)
        self.addCleanup(b.close)
        page = b.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(10000)
        self.errors, self.frames = [], []
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.addCleanup(lambda: self.assertEqual([], self.errors))
        page.on("websocket", lambda ws: ws.on("framereceived", lambda d: self.frames.append(d)))
        page.goto(f"http://127.0.0.1:{self.port}/obs/")
        page.locator("#conn-st.on").wait_for()
        return page

    def open_run(self, page, name):
        page.locator(".agent-h", has_text=name).click()
        page.locator(".run-li", has_text=f"lauf-{name}").first.click()

    def steps(self, page):
        return page.locator("#step-tl .step .step-id").all_inner_texts()

    def stat(self, page):
        return page.locator(".stats-row .stat-v").first.inner_text()

    def prompts(self):
        return sum("NURBEIMOEFFNEN" in str(f) for f in self.frames)

    def watch(self, p, name):
        page = self.page()
        p.begin(f"run_agent({name!r}, 8, pause=0.5, wait=2.5)")
        self.open_run(page, name)
        page.locator("#live-ind .live-tag").wait_for()
        page.locator("#step-tl .step").nth(3).wait_for()                # grows without a reload
        self.assertIn(f"Frage an {name}", page.locator("#content").inner_text())
        page.locator("#live-ind .live-tag").wait_for(state="detached")
        p._answer(20)                                                   # by now the scanner has told it too
        page.wait_for_function("document.querySelectorAll('#step-tl .step').length >= 8")
        want = [f"step {n}" for n in range(1, 9)]
        self.assertEqual([s.replace("▼", "").strip() for s in self.steps(page)], want)
        self.assertEqual(self.stat(page), "8")
        row = page.locator(".run-li", has_text=f"lauf-{name}")
        self.assertEqual(row.count(), 1)
        self.assertNotIn("◐", row.inner_text())                         # finished, not live again

    def test_run_of_the_own_process(self):
        self.watch(self.web, "seite-eigen")

    def test_run_of_a_foreign_process(self):
        """Its steps come twice: over tb_com and from the disk scanner."""
        self.watch(self.agent, "seite-fremd")

    def test_steps_are_not_doubled_while_live(self):
        page = self.page()
        self.agent.begin("run_agent('doppelt', 8, pause=0.7)")
        self.open_run(page, "doppelt")
        page.locator("#step-tl .step").nth(5).wait_for()
        seen = self.steps(page)
        self.assertEqual(len(seen), len(set(seen)), seen)
        self.agent._answer(20)

    def test_prompt_is_fetched_when_opened(self):
        page = self.page()
        self.agent.begin("run_agent('klapp', 6, pause=1.0, prompt='NURBEIMOEFFNEN')")
        self.open_run(page, "klapp")
        page.locator("#step-tl .step").nth(2).wait_for()
        self.assertEqual(self.prompts(), 0)
        for live in (True, False):
            with self.subTest(live=live):
                box = page.locator("#step-tl .step", has_text="step 2").first
                box.locator(".llm-toggle").click()
                text = box.locator(".llm-detail-content").first
                text.get_by_text("NURBEIMOEFFNEN-2-ENDE").wait_for()
                self.assertNotIn("NURBEIMOEFFNEN-3-ENDE", text.inner_text())
                self.assertEqual(text.locator(".msg").count(), 3)
                asked = self.prompts()
                if live:
                    page.locator("#live-ind .live-tag").wait_for(state="detached", timeout=15000)
                    self.agent._answer(20)
                else:                                                   # remembered: closing and opening asks once
                    box.locator(".llm-toggle").click()
                    box.locator(".llm-toggle").click()
                    page.wait_for_timeout(300)
                    self.assertEqual(self.prompts(), asked)
