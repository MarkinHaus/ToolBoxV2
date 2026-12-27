"""Bloecke pruefen, ausfuehren, als Flow speichern (specs §4, §12, E8, E9)."""
import ast
import copy
import unittest

from toolboxv2.tb_core.localUI import blocks as B

from ._helpers import SUM_FLOW, ref, v

FUNCS = {"Probe.add": [{"name": "a", "required": True}, {"name": "b", "required": False}],
         "Probe.items": [{"name": "n", "required": False}],
         "Probe.boom": []}


class Base(unittest.IsolatedAsyncioTestCase):

    async def call(self, kind, name, args):
        self.calls.append((kind, name, args))
        if name == "Probe.add":
            return args["a"] + args.get("b", 2)
        if name == "Probe.items":
            return list(range(1, args.get("n", 3) + 1))
        if name == "Probe.boom":
            raise ValueError("absichtlich kaputt")
        return f"{kind}:{name}"

    def setUp(self):
        self.calls = []

    async def run_(self, blocks, **args):
        return await B.run(blocks, args, self.call)

    def errors(self, blocks, **kw):
        return B.validate(blocks, functions=FUNCS, flows={"anderer"}, **kw)

    def bad(self, block_id, blocks, **kw):
        errs = self.errors(blocks, **kw)
        self.assertIn(block_id, [e["block"] for e in errs], errs)
        self.assertTrue(all(e["message"] for e in errs))


def out(content, fmt="text"):
    return {"id": "o", "type": "output", "format": fmt, "content": content}


class RunTest(Base):

    async def test_values_flow_from_block_to_block(self):
        self.assertEqual({"type": "text", "value": "Summe: 15"}, await self.run_(SUM_FLOW, zahl=5))
        self.assertEqual([("function", "Probe.add", {"a": 5, "b": 10})], self.calls)

    async def test_if_takes_exactly_one_branch(self):
        self.assertEqual("gross", (await self.run_(SUM_FLOW, zahl=100))["value"])

    async def test_inputs_are_converted_and_defaults_used(self):
        """Ein Formular schickt Text: "5" wird zur Zahl, wort hat eine Vorgabe."""
        self.assertEqual("Summe: 15", (await self.run_(SUM_FLOW, zahl="5"))["value"])
        self.assertEqual("Neu: 15", (await self.run_(SUM_FLOW, zahl="5", wort="Neu"))["value"])

    async def test_bool_text_false_is_false(self):
        b = [{"id": "s", "type": "start", "inputs": [{"name": "x", "type": "bool"}]}, out(ref("s.x"), "text")]
        for text, want in (("false", "False"), ("true", "True"), (False, "False")):
            self.assertEqual(want, (await self.run_(b, x=text))["value"])

    async def test_missing_or_wrong_input_names_the_start_block(self):
        for args in ({}, {"zahl": "viel"}):
            with self.assertRaises(B.BlockError) as e:
                await self.run_(SUM_FLOW, **args)
            self.assertEqual("s", e.exception.block)
            self.assertIn("zahl", str(e.exception))
        self.assertEqual([], self.calls)

    async def test_operators(self):
        table = [("eq", 1, 1, True), ("eq", 1, 2, False), ("ne", 1, 2, True), ("ne", 1, 1, False),
                 ("gt", 2, 1, True), ("gt", 1, 1, False), ("lt", 1, 2, True), ("lt", 2, 2, False),
                 ("contains", "abc", "b", True), ("contains", [1, 2], 3, False),
                 ("empty", "", None, True), ("empty", [], None, True), ("empty", None, None, True),
                 ("empty", 0, None, False), ("not_empty", [1], None, True), ("not_empty", "", None, False)]
        for op, left, right, want in table:
            with self.subTest(op=op, left=left, right=right):
                b = [{"id": "w", "type": "if", "left": v(left), "op": op, "right": v(right),
                      "then": [out(v("ja"))], "else": [{**out(v("nein")), "id": "o2"}]}]
                self.assertEqual("ja" if want else "nein", (await self.run_(b))["value"])

    async def test_incomparable_values_fail_at_the_if_block(self):
        b = [{"id": "w", "type": "if", "left": v("a"), "op": "gt", "right": v(1), "then": [], "else": []}]
        with self.assertRaises(B.BlockError) as e:
            await self.run_(b)
        self.assertEqual("w", e.exception.block)

    async def test_each_collects_last_result_per_item(self):
        b = [{"id": "l", "type": "function", "target": "Probe.items", "args": {"n": v(3)}},
             {"id": "e", "type": "each", "list": ref("l"),
              "do": [{"id": "x", "type": "function", "target": "Probe.add", "args": {"a": ref("e.item"), "b": v(1)}}]},
             out(ref("e"), "table")]
        self.assertEqual({"type": "table", "value": [2, 3, 4]}, await self.run_(b))

    async def test_each_limit_1000(self):
        def b(n):
            return [{"id": "e", "type": "each", "list": v(list(range(n))),
                     "do": [{"id": "x", "type": "value", "name": "x", "value": 1}]}]
        self.assertEqual(1000, len((await self.run_(b(1000)))["value"]))
        with self.assertRaises(B.BlockError) as e:
            await self.run_(b(1001))
        self.assertEqual("e", e.exception.block)
        self.assertIn("1000", str(e.exception))

    async def test_each_over_text_is_an_error(self):
        b = [{"id": "e", "type": "each", "list": v("abc"), "do": []}]
        with self.assertRaises(B.BlockError):
            await self.run_(b)

    async def test_failure_stops_and_names_block(self):
        b = [{"id": "k", "type": "function", "target": "Probe.boom", "args": {}},
             {"id": "f", "type": "function", "target": "Probe.add", "args": {"a": v(1)}}]
        with self.assertRaises(B.BlockError) as e:
            await self.run_(b)
        self.assertEqual("k", e.exception.block)
        self.assertIn("absichtlich kaputt", str(e.exception))
        self.assertEqual(["Probe.boom"], [c[1] for c in self.calls])

    async def test_text_template_evaluates_nothing(self):
        """E8: kein eval, keine Attributzugriffe; Klammern ohne Namen bleiben stehen."""
        b = [{"id": "t", "type": "text", "template": "{x} {} {{y}} {x.__class__} {1+1}", "args": {"x": v("A")}},
             out(ref("t"))]
        self.assertEqual("A {} {{y}} {x.__class__} {1+1}", (await self.run_(b))["value"])

    async def test_inserted_value_is_not_expanded_again(self):
        b = [{"id": "t", "type": "text", "template": "{x}{y}", "args": {"x": v("{y}"), "y": v("B")}}, out(ref("t"))]
        self.assertEqual("{y}B", (await self.run_(b))["value"])

    async def test_html_output_and_result_without_output_block(self):
        self.assertEqual({"type": "html", "value": "<b>x</b>"}, await self.run_([out(v("<b>x</b>"), "html")]))
        self.assertEqual({"type": "json", "value": 3},
                         await self.run_([{"id": "f", "type": "function", "target": "Probe.add", "args": {"a": v(1)}}]))

    async def test_flow_block_calls_the_flow(self):
        await self.run_([{"id": "n", "type": "flow", "target": "anderer", "args": {"q": v(1)}}])
        self.assertEqual([("flow", "anderer", {"q": 1})], self.calls)


class ValidateTest(Base):

    def test_good_flow_has_no_errors(self):
        self.assertEqual([], self.errors(SUM_FLOW))

    def test_unknown_function_flow_type_op_format(self):
        self.bad("f", [{"id": "f", "type": "function", "target": "Probe.nix", "args": {}}])
        self.bad("f", [{"id": "f", "type": "flow", "target": "nix", "args": {}}])
        self.bad("f", [{"id": "f", "type": "python", "code": "1"}])
        self.bad("w", [{"id": "w", "type": "if", "left": v(1), "op": "eval", "right": v(1), "then": [], "else": []}])
        self.bad("o", [out(v(1), "exe")])

    def test_parameters_are_checked(self):
        self.bad("f", [{"id": "f", "type": "function", "target": "Probe.add", "args": {"a": v(1), "zz": v(1)}}])
        self.bad("f", [{"id": "f", "type": "function", "target": "Probe.add", "args": {"b": v(1)}}])

    def test_references_only_to_visible_earlier_blocks(self):
        add = {"id": "f", "type": "function", "target": "Probe.add", "args": {"a": ref("spaeter")}}
        self.bad("f", [add, {"id": "spaeter", "type": "value", "name": "x", "value": 1}])
        with self.subTest("aus einem Zweig heraus"):
            b = copy.deepcopy(SUM_FLOW) + [{"id": "z", "type": "output", "format": "text", "content": ref("t")}]
            self.bad("z", b)
        with self.subTest("Element ausserhalb der Schleife"):
            self.bad("o", [{"id": "e", "type": "each", "list": v([1]), "do": []}, out(ref("e.item"))])
        with self.subTest("unbekannte Eingabe"):
            b = copy.deepcopy(SUM_FLOW)
            b[1]["args"]["a"] = ref("s.nix")
            self.bad("f", b)

    def test_duplicate_ids_are_found_in_branches(self):
        b = copy.deepcopy(SUM_FLOW)
        b[2]["else"][0]["id"] = "f"
        self.bad("f", b)

    def test_flow_must_not_call_itself(self):
        b = [{"id": "n", "type": "flow", "target": "anderer", "args": {}}]
        self.assertEqual([], self.errors(b, name="ganz_anders"))
        self.bad("n", b, name="anderer")

    def test_garbage_is_reported_not_raised(self):
        for b in ([1], [{}], [{"id": "f", "type": "function"}], [{"id": "e", "type": "each", "list": 3, "do": 4}], "x"):
            with self.subTest(b=b):
                self.assertTrue(self.errors(b))


class FileTest(Base):

    def test_roundtrip_through_real_python(self):
        """E9: gueltiges Python mit NAME, BLOCKS, run; Texte mit Sonderzeichen ueberleben."""
        b = copy.deepcopy(SUM_FLOW)
        b[2]["then"][0]["content"] = v('"""\n\\ \u2028 {x} \' ä None True')
        src = B.render_flow("mein_ablauf", b, title='Titel """ mit \\ Haken', by_isaa=True)
        names = {n.targets[0].id for n in ast.parse(src).body if isinstance(n, ast.Assign)}
        self.assertLessEqual({"NAME", "BLOCKS"}, names)
        self.assertEqual({"name": "mein_ablauf", "title": 'Titel """ mit \\ Haken', "blocks": b, "by_isaa": True},
                         B.read_flow(src))

    def test_generated_run_uses_the_blocks(self):
        ns = {}
        exec(compile(B.render_flow("x", SUM_FLOW), "x.py", "exec"), ns)
        self.assertEqual("x", ns["NAME"])
        self.assertEqual(SUM_FLOW, ns["BLOCKS"])
        self.assertTrue(callable(ns["run"]))

    def test_read_never_executes_and_ignores_foreign_flows(self):
        self.assertIsNone(B.read_flow('NAME = "x"\nasync def run(app, args): pass\n'))
        self.assertIsNone(B.read_flow('NAME = "x"\nBLOCKS = __import__("os").abort()\n'))
        self.assertIsNone(B.read_flow("def kaputt(:"))


if __name__ == "__main__":
    unittest.main()
