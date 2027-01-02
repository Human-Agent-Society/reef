"""The log of a ``reef serve`` process: Reef's INFO lines with their source, and no secret."""

import logging
import subprocess
import sys

from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.executor.arguments import native_arguments
from reef.inference.local_engine import option_names

WRITE_LINES = """
import logging
from reef.deploy.log_format import configure_logging
configure_logging()
logging.getLogger("reef.control.workers.served_models").info("waits for the lease")
logging.getLogger("aiohttp.access").info("GET /reef/files?signature=secret")
logging.getLogger("httpx").info("GET http://host/?signature=secret")
logging.getLogger("httpx").warning("a warning")
"""


@settings(deadline=None)
@given(
    options=st.dictionaries(
        st.from_regex(r"[a-z]{2,8}(-[a-z]{2,8})?", fullmatch=True),
        st.text("SECRET0123456789=", min_size=6).map(lambda value: f"<{value}>"),
        max_size=4,
    )
)
@example(options={"hf-token": "<SECRET>"})
@example(options={"api": "<SECRET=--x>"})
def test_the_logged_engine_command_names_each_option_and_holds_no_value(options: dict[str, str]) -> None:
    program = ["env", "HF_TOKEN=<SECRET>", "python", "-m", "sglang.launch_server", "-k", "<SECRET>"]
    command = [*program, "--host", "127.0.0.1", *native_arguments(options)]
    logged = option_names(command)
    assert logged == " ".join(["--host", *(f"--{name}" for name in options)])
    assert not any(value in logged for value in ("<SECRET>", *options.values()))


def test_a_server_process_logs_its_info_lines_and_no_request_url_of_a_library() -> None:
    done = subprocess.run([sys.executable, "-c", WRITE_LINES], capture_output=True, text=True, check=True)
    lines = done.stderr.splitlines()
    assert len(lines) == 2, done.stderr
    assert lines[0].endswith(f"reef.control.workers.served_models {logging.getLevelName(20)} waits for the lease")
    assert lines[1].endswith("httpx WARNING a warning")
