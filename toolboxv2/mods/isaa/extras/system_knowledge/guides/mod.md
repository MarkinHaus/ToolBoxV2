# Create a mod

A mod is a Python file or package whose functions the ToolBox offers everywhere: terminal, HTTP, flows, agents.
Use a flow instead if existing functions only need to be combined (`tb_guide('flow')`).

1. Check that it does not exist yet: `tb_search("<what it does>")`.
2. `create_mod(name, template, description)`. It lands in `TB_HOME/mods`, never in the package.

| Template | For |
|---|---|
| `basic` | one file with plain functions |
| `hybrid` | sync, async, HTTP and cache side by side |
| `async_service` | a connection that stays open |
| `api_endpoint` | HTTP routes |
| `websocket` | live connections |

3. `vfs_mount("<folder create_mod named>", "/MyMod")`, then replace the example functions with `vfs_shell`:

```python
from toolboxv2 import App, Result, get_app

Name = "MyMod"                      # same name as the file
export = get_app(f"{Name}.Export").tb
version = "0.0.1"

@export(mod_name=Name, version=version)
def add(a: int, b: int = 2) -> Result:
    """One sentence: search, forms and agents show it."""
    return Result.ok(data=a + b)
```

4. `check_mod(name)`, then `check_mod(name, "add", '{"a": 1}')`. Repeat until it says OK.
5. Tell the user what it does and how to start it: `tb -c MyMod add --kwargs a=1`.

| Topic | Rule |
|---|---|
| Parameters | type hints and defaults: forms and flows are built from them |
| Answer | `Result.ok(data=…)`, `Result.default_user_error("…")`, `Result.html("…")` |
| App access | first parameter `app: App`; other mods with `await app.a_run_any(("Mod", "fn"), get_results=True, kwargs_={…})` |
| HTTP | `api=True` gives `/api/MyMod/add`; sign-in is needed unless the name starts with `open` |
| Start, end | `initial=True`, `exit_f=True` |
| Paths | from `toolboxv2.tb_manifest`, for example `data_root()`; never the working directory |
| Texts for people | German and English: `from toolboxv2.tb_core.lang import T` |

Loading it at every start (manifest `mods.init_modules`) only after the user said yes.
