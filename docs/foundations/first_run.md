# First Run — ToolBoxV2 Onboarding

> What happens when you run `tb` for the first time.

`tb` reads `app.profile` from `tb-manifest.yaml`. Without a profile it asks three questions, writes the answers and then
opens the CLI:

1. **Profile**: `local`, `server` or `developer`
2. **Access to a language model** (optional): checked and saved to `.env`
3. **Account** (optional): starts the login

Without a terminal nothing is asked: the profile becomes `local`, and `tb` prints the same overview as `tb status`.

## Without questions (scripts, CI, assistants)

```bash
tb -init server        # or: local, developer; prints one line of JSON
```

## Change it later

```bash
tb manifest set app.profile developer
tb manifest set app.language en      # de or en: local web interface and CLI
tb -init config        # keys, models, paths
```

## Where it is in the code

| What | Where |
|---|---|
| Profiles, read and set, state of the account | `toolboxv2/utils/system/profile.py` |
| The three questions | `toolboxv2/tb_core/localCLI/setup.py` |
| The CLI itself | `toolboxv2/tb_core/localCLI/` ([specs](../../toolboxv2/tb_core/localCLI/specs.md)) |

<!-- verified: toolboxv2/utils/system/profile.py::PROFILES,run_first_run,apply_profile -->
<!-- verified: toolboxv2/tb_core/localCLI/setup.py::ask -->
