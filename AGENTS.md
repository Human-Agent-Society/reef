# Reef

[`reef/README.md`](reef/README.md) maps each package to its layer and its job. Read it to find the owner of a change.
For a new recipe, copy `recipes/minimal/`; for an example with a harness, copy `recipes/basic/examples/arithmetic/`.

Work in the repository's `.venv`. [Development](docs/contributing/development.rst) has the setup. Before you finish:

```bash
source .venv/bin/activate
pre-commit run --all-files  # reads tracked files only, so `git add` new files first
python -m mypy
GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null python -m pytest tests/contributing tests/<suites you changed> -n 8
```

A failing check names the fix, such as the `--write` command of a generated page. Fix the code; do not add a
suppression or raise a baseline. Report the checks that you did not run.

To prove a change through the HTTP API of a running Reef, follow
[verify-reef](.agents/skills/verify-reef/SKILL.md).

For an issue or a pull request, follow [CONTRIBUTING.md](CONTRIBUTING.md), which says when an RFC comes first, and
disclose the AI assistance.
