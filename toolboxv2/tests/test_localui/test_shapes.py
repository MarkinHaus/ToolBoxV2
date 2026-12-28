"""Value block: what a function wants is read from its source, and it gets the real object (specs §4c)."""
import unittest

from toolboxv2.tb_core.localUI import catalog as C
from toolboxv2.tb_core.localUI import shapes
from toolboxv2.tb_core.localUI.tests._helpers import UICase, v

KINDS = '''from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, Field


class Mode(str, Enum):
    FAST = "fast"
    SAFE = "safe"


class Base(BaseModel):
    host: str = Field(description="Where to")


class Target(Base):
    port: int = 80
    mode: Mode = Mode.SAFE


@dataclass
class Step:
    name: str
    weight: float = 1.5
    tags: list[str] = field(default_factory=list)


class Plain:
    """Made by hand."""
    def __init__(self, title: str, target: Target, times: int = 2):
        self.title, self.target, self.times = title, target, times
'''
FORMS = '''"""Formen"""
from typing import Literal, Optional
from toolboxv2 import get_app
from .kinds import Mode, Plain, Step, Target
print("GELADEN")

Name = "Formen"
version = "0.0.1"
export = get_app(f"{Name}.Export").tb


@export(mod_name=Name, version=version)
def reach(target: Target, steps: list[Step], again: Optional[Target] = None):
    return f"{type(target).__name__} {target.host}:{target.port} {target.mode.name} {[(type(s).__name__, s.weight) for s in steps]} {again}"


@export(mod_name=Name, version=version)
def plain(p: Plain):
    return f"{type(p).__name__} {p.title} {type(p.target).__name__} {p.target.port} {p.times}"


@export(mod_name=Name, version=version)
def pick(mode: Mode, how: Literal["a", 1] = "a"):
    return f"{type(mode).__name__} {how!r}"


@export(mod_name=Name, version=version)
def loose(data: dict[str, int] | Plain, text: str = ""):
    return type(data).__name__
'''


class ShapeCase(UICase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = cls.home.path / "mods" / "Formen"
        folder.mkdir(parents=True)
        (folder / "kinds.py").write_text(KINDS, encoding="utf-8")
        (folder / "__init__.py").write_text(FORMS, encoding="utf-8")

    def param(self, fn, name):
        return next(p for p in self.ui.item("function", fn)["params"] if p["name"] == name)

    def flow(self, target, value, param):
        self.ui.post("flow/save", name="form", title="", blocks=[
            {"id": "w", "type": "value", "value": value},
            {"id": "f", "type": "function", "target": target, "args": {param: {"ref": "w"}}}])
        return self.ui.run("flow", "form")


class ReadTest(ShapeCase):

    def test_fields_with_inheritance_defaults_and_choices(self):
        s = self.param("Formen.reach", "target")["shape"]
        self.assertEqual(("object", "Target"), (s["kind"], s["name"]))
        self.assertEqual([("host", True, None), ("port", False, 80), ("mode", False, None)],
                         [(f["name"], f["required"], f.get("default")) for f in s["fields"]])
        self.assertEqual("Where to", s["fields"][0]["desc"])
        self.assertEqual(["fast", "safe"], s["fields"][2]["shape"]["options"])

    def test_dataclass_in_a_list_and_a_class_with_init(self):
        s = self.param("Formen.reach", "steps")["shape"]
        self.assertEqual(["name", "weight", "tags"], [f["name"] for f in s["of"]["fields"]])
        s = self.param("Formen.plain", "p")["shape"]
        self.assertEqual([("title", "str"), ("target", "object"), ("times", "int")],
                         [(f["name"], f["shape"]["kind"]) for f in s["fields"]])
        self.assertTrue(self.param("Formen.reach", "again")["shape"]["optional"])
        self.assertEqual(["a", 1], self.param("Formen.pick", "how")["shape"]["options"])

    def test_simple_types_stay_as_they_were(self):
        self.assertNotIn("shape", self.param("Formen.loose", "text"))

    def test_real_classes_of_the_package(self):
        found = {(i["name"], p["name"]): p["shape"] for i in C.load()["items"] for p in i["params"] if "shape" in p}
        self.assertEqual("object", found["Canvas.save_session", "data"]["kind"])
        self.assertIn("enum", [s["kind"] for s in found.values()])


class CallTest(ShapeCase):

    def test_model_list_of_dataclasses_and_class(self):
        self.ui.post("flow/save", name="alles", title="", blocks=[
            {"id": "t", "type": "value", "value": {"host": "a", "mode": "fast"}},
            {"id": "s", "type": "value", "value": [{"name": "x", "weight": 2}]},
            {"id": "f", "type": "function", "target": "Formen.reach", "args": {"target": {"ref": "t"}, "steps": {"ref": "s"}}}])
        r = self.ui.run("flow", "alles")
        self.assertEqual("Target a:80 FAST [('Step', 2.0)] None", r["output"]["value"], r)
        r = self.flow("Formen.plain", {"title": "T", "target": {"host": "h", "port": 9}}, "p")
        self.assertEqual("Plain T Target 9 2", r["output"]["value"], r)

    def test_choice_and_a_value_the_function_takes_as_it_is(self):
        self.assertEqual("Mode 'a'", self.flow("Formen.pick", "safe", "mode")["output"]["value"])
        self.assertEqual("dict", self.flow("Formen.loose", {"title": 1}, "data")["output"]["value"])

    def test_form_takes_choices_and_json(self):
        r = self.ui.run("function", "Formen.pick", mode="fast", how="1")
        self.assertEqual("Mode 1", r["output"]["value"], r)
        r = self.ui.run("function", "Formen.plain", p='{"title": "T", "target": {"host": "h"}}')
        self.assertEqual("Plain T Target 80 2", r["output"]["value"], r)

    def test_wrong_value_is_named_at_its_block_before_anything_runs(self):
        for value, text in (({}, "p.title fehlt"), ({"title": "T", "target": {"host": "h", "port": "x"}}, "p.target.port: ganze Zahl"),
                            ("x", "Felder von Plain")):
            with self.subTest(value):
                body = self.refused(400, "POST", "flow/save", {"name": "falsch", "title": "", "blocks": [
                    {"id": "w", "type": "value", "value": value},
                    {"id": "f", "type": "function", "target": "Formen.plain", "args": {"p": {"ref": "w"}}}]})
                self.assertIn("Block w: ", body)
                self.assertIn(text, body)


class BuildTest(unittest.TestCase):

    def test_result_of_an_earlier_step_with_a_wrong_field_names_it(self):
        from pydantic import BaseModel

        class M(BaseModel):
            port: int

        def fn(m: M):
            return m
        with self.assertRaisesRegex(ValueError, "^m.port: "):
            shapes.build(fn, {"m": {"port": "x"}})
        self.assertEqual({"m": M(port=1)}, shapes.build(fn, {"m": {"port": 1}}))
        self.assertEqual({"m": {"a": 1}}, shapes.build(None, {"m": {"a": 1}}))


if __name__ == "__main__":
    unittest.main()
