# Create a flow

A flow combines existing functions from blocks. The user sees and edits it as blocks in the local UI (`tb local-ui`).

1. `list_flows()`: extend one marked `[editierbar]` instead of making a second one.
2. `search_functions("<word>")` gives `Mod.function(parameters)`. Never invent a function or a parameter.
   If the function is missing, create a mod first (`tb_guide('mod')`).
3. `create_flow(name, title, blocks)`. Every mistake comes back as text and nothing is saved.
4. `get_flow(name)` to read it, `edit_flow(name, blocks)` to replace all its blocks.
5. You never start a flow. Tell the user: open it in the local UI, or `tb -m <name>`.

| Block | Fields |
|---|---|
| `start` | `inputs`: `[{"name", "type": str/int/float/bool, "default"}]` |
| `function`, `flow` | `target`, `args` |
| `value`, `text` | `value`; `template` with `{x}` and `args` |
| `if` | `left`, `op` (eq ne gt lt contains empty not_empty), `right`, `then`, `else` |
| `each` | `list`, `do`; the item is `{"ref": "<id>.item"}` |
| `output` | `format` (text, table, html), `content` |

A value is `{"value": x}` or `{"ref": "<id of an earlier block>"}`; an input is `{"ref": "<start id>.<name>"}`.

```json
[{"id": "s", "type": "start", "inputs": [{"name": "n", "type": "int", "default": 3}]},
 {"id": "t", "type": "text", "template": "n = {n}", "args": {"n": {"ref": "s.n"}}},
 {"id": "o", "type": "output", "format": "text", "content": {"ref": "t"}}]
```

Schedules and triggers are set by the user in the local UI. Flows live in `TB_HOME/flows`.
