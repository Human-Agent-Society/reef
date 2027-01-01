"""Git transport and blob round trips through local processes."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.git_client import GitClient


# Fixes: 188a29f7a
@pytest.mark.property
@settings(max_examples=24, deadline=None)
@example(b"\r\nna\xc3\xafve \xff\n")
@given(st.binary(max_size=2048))
def test_git_blob_round_trips_across_timed_and_untimed_commands(payload):
    # Keep the command wrapper's intentional outer strip away from the data.
    original = b"[" + payload + b"]"
    text = original.decode("utf-8", "surrogateescape")
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        client = GitClient(directory)
        client.git("init", "--quiet")
        ids = []
        for write_timeout, read_timeout in ((None, 30.0), (30.0, None)):
            oid = client.run(
                ("git", "hash-object", "-w", "--stdin"), cwd=directory, input_text=text, timeout_s=write_timeout
            )
            ids.append(oid)
            output = client.run(("git", "cat-file", "blob", oid), cwd=directory, timeout_s=read_timeout)
            assert output.encode("utf-8", "surrogateescape") == original
        assert ids[0] == ids[1]
