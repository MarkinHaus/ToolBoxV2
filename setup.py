"""Everything else is in pyproject.toml. Here only: the docs lie beside the package and have to get into the wheel,
isaa looks them up there (toolboxv2/mods/isaa/extras/system_knowledge/search.py)."""
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

DOCS = Path(__file__).parent / "docs"
LEFT_OUT = {"ci_analysis", "prompts", "wp3_prompts"}


class WithDocs(build_py):
    def run(self):
        super().run()
        if getattr(self, "editable_mode", False):
            return
        target = Path(self.build_lib) / "toolboxv2" / "_docs"
        for page in DOCS.rglob("*.md"):
            rel = page.relative_to(DOCS)
            if not LEFT_OUT & set(rel.parts):
                (target / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(page, target / rel)


setup(cmdclass={"build_py": WithDocs})
