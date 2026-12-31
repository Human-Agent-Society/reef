"""Allow ``python -m reef.deploy`` as an alias for ``reef serve``."""

from reef.core.errors import DeployConfigError
from reef.deploy.orchestrator import main

if __name__ == "__main__":
    try:
        main()
    except DeployConfigError as exc:
        raise SystemExit(f"[reef] ERROR: {exc}") from exc
