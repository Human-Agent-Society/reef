"""reef CLI: entry point for reef.

Usage:
  reef serve --inference.upstream-url URL      # connect a provider
  reef serve -c path/to/stack.yaml             # start a configured stack

`reef serve` starts local inference or a provider deployment without YAML, or reads
a config's components and assembles their processes. Run `reef serve --help` for
config options; the configuration reference documents the layout.

A deployment file holds no recipe: a scenario mounts its recipe. ``reef scenario
mount`` mounts a recipe file on a scenario of a running Reef. ``reef recipe run``
runs a recipe directory (``recipe.yml``) on a scenario, round by round. ``reef token
create`` makes a token for a client of one scenario.
"""

from __future__ import annotations

import sys

_COMMANDS = {"serve", "scenario", "recipe", "token"}


def _help_text():
    return """\
usage: reef <command> [options]

  serve     Start inference, connect a provider, or run a configured stack (-c CONFIG)
  scenario  Mount a recipe file on a scenario of a running Reef
  recipe    Run a recipe directory on a scenario of a running Reef (run, status, stop)
  token     Make a token for a client of one scenario

  --version   Print the installed reef version

Examples:
  reef serve --provider openai
  reef serve --inference.upstream-url http://localhost:8000
  reef serve -c path/to/serve-sglang.yaml
  reef serve -c path/to/serve.yaml
  reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen3-8B
  reef token create demo --expires-in 30d
"""


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)

    if not argv:
        print(_help_text(), file=sys.stderr)
        sys.exit(2)

    if argv[0] in ("-h", "--help"):
        print(_help_text())
        sys.exit(0)

    if argv[0] in ("-V", "--version"):
        from reef.core.version import __version__

        print(f"reef {__version__}")
        sys.exit(0)

    cmd = argv[0]
    rest = argv[1:]

    if cmd not in _COMMANDS:
        print(f"reef: unknown command '{cmd}'\n", file=sys.stderr)
        print(_help_text(), file=sys.stderr)
        sys.exit(2)

    from reef.core.errors import DeployConfigError

    # Each branch imports its own command. Only ``serve`` needs the service stack, which is slow to import.
    try:
        if cmd == "scenario":
            from reef.deploy.scenario_cli import main as scenario_main

            scenario_main(rest)
        elif cmd == "recipe":
            from reef.deploy.recipe_cli import main as recipe_main

            recipe_main(rest)
        elif cmd == "token":
            from reef.deploy.token_cli import main as token_main

            token_main(rest)
        else:
            from reef.deploy.orchestrator import DeployStartupError
            from reef.deploy.orchestrator import main as serve_main

            try:
                serve_main(rest)
            except DeployStartupError as exc:
                print(f"[reef] ERROR: {exc}", file=sys.stderr)
                sys.exit(1)
    except DeployConfigError as exc:
        # Deploy config errors are typed library errors; the CLI owns the exit.
        print(f"[reef] ERROR: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
