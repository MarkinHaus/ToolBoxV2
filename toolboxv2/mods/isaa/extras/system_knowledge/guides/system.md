# The ToolBox at a glance

| Part | What it does | Read |
|---|---|---|
| `tb_manifest` | `TB_HOME`, all paths, `tb-manifest.yaml` | `docs:devdocs/tb_way/tb_manifest/03_verwendung.md` |
| `tb_logger` | logs in `TB_HOME/logs`, `tb logs` | `docs:devdocs/tb_way/tb_logger/03_verwendung.md` |
| `tb_data` | encrypted storage and sync | `pkg:tb_data/README.MD` |
| `tb_com` | messages and tasks between processes and machines | `pkg:tb_com/README.MD` |
| `tb_web` | one port for HTTP, WebSocket, SSE, background runs; FastTB | `docs:runtime/fasttb.md` |
| `tb_core` | local UI, terminal menu, languages | `pkg:tb_core/README.MD` |
| `mods` | features with exported functions; `isaa` is the agent system | `tb_search(…, "mod")` |
| `flows` | automations and terminal programs | `tb_search(…, "flow")` |

Mods and flows are looked up in the package, then `TB_HOME`, then `EXTERNAL_PATH_RUNNABLE`. The first of a name wins.
What the user or you create belongs to `TB_HOME`.

| Command | Does |
|---|---|
| `tb` | terminal menu |
| `tb local-ui` | local UI in the browser |
| `tb -c Mod function --kwargs a=1` | call a function |
| `tb -m flow` | start a flow |
| `tb status`, `tb logs` | state, errors |
| `tb manifest show`, `tb manifest set key value` | settings |
| `tb --test area` | tests |
| `tb help` | every command |

Functions and parameters: `tb_search(query, "function")`, it reads the code. Where docs and code differ, the code is right.
