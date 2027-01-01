"""Git transport and blob round trips through local processes."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.git_client import GitClient
from reef.artifact.sources import S3PrefixFiles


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


@pytest.mark.unit
def test_staging_s3_files_requires_the_etag_listed_for_each_key(tmp_path):
    from botocore.exceptions import ClientError

    from reef.artifact.sources import SourceChangedError

    client = Mock()
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "set/./a.jsonl", "ETag": '"old"'}]}
    ]
    source = S3PrefixFiles("s3://bucket/set", client, (ClientError,))
    client.get_object.side_effect = ClientError({"Error": {"Code": "PreconditionFailed"}}, "GetObject")
    with pytest.raises(SourceChangedError):
        source.stage_files(tmp_path, ["a.jsonl"])
    client.get_object.assert_called_once_with(Bucket="bucket", Key="set/./a.jsonl", IfMatch='"old"')
    assert not list(tmp_path.iterdir())
    client.get_object.side_effect = ClientError({"Error": {"Code": "SlowDown"}}, "GetObject")
    with pytest.raises(ArtifactSourceError):
        source.stage_files(tmp_path, ["a.jsonl"])
