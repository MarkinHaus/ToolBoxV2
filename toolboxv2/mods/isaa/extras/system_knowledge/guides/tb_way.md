# The TB way

How the ToolBox itself is changed. For a small mod or flow of the user, only the rules below apply.

| Step | Result | Gate |
|---|---|---|
| 1 Analysis | what exists, callers, breaks; questions to the owner | answers |
| 2 Specs | `specs.md` with numbered decisions: the source of truth | "Specs freigeben" |
| 3 Tests | check exactly the specs, red while the code is missing | "Tests freigeben", then frozen |
| 4 Build | code until the tests are green, callers moved, old code deleted | approval |
| 5 Operation | wheel, installer, desktop, Docker, existing users: really run | approval |

After each step the owner gets `patches/OODA<n>_*.patch` and a report. The patch is checked in a clean worktree first:
it applies, the tree is identical, the tests run.

Rules:
- Ask instead of guessing, with options and a recommendation. Never skip a gate.
- Reports and specs are readable in 2 to 6 minutes: tables, no padding.
- Every check has a counter-check: break the code, the test must turn red.
- Errors are loud: no `except Exception: pass`.
- One rule, one place. Paths only from `tb_manifest`; the only path variable is `TB_HOME`.
- Every text a person sees exists in German and English, in the same commit.
- No `tb_*` package imports from `utils`, `toolbox`, `mods` or `flows`.
- Compare with the baseline: same suite, same command, "neu rot: 0". Tests run through `tb --test`.
- Report finds outside the task instead of fixing them silently. What did not run is reported as blocked.

More: `docs:devdocs/tb_way/README.md`, `docs:devdocs/tb_way/testen/konvention.md`, `docs:devdocs/testing_guide.md`.
