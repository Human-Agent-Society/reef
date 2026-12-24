"""Send the resolved URL and first bearer token to the launcher through a private pipe."""

import sys
from contextlib import redirect_stdout

from reef.deploy.orchestrator import load_service_settings

if __name__ == "__main__":
    if sys.stdout.isatty():
        raise SystemExit("Use run.sh to load the service credentials.")
    with redirect_stdout(sys.stderr):
        settings = load_service_settings(sys.argv[1])
    if settings.port == 0:
        raise SystemExit(
            "For Guidance-TTT, set a fixed reef.port so the launcher knows the service URL before startup."
        )
    token = settings.tokens[0] if settings.tokens else ""
    sys.stdout.write(f"http://127.0.0.1:{settings.port}\0{token}\0")
