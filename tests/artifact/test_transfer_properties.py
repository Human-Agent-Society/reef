"""Binary transport and failure boundaries using local processes and an in-memory object store."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.git_client import GitClient
from reef.artifact.sources import FileReader, S3PrefixFiles


# Fixes: 188a29f7a
@pytest.mark.unit
@settings(max_examples=24, deadline=None)
@example(b"\r\nna\xc3\xafve \xff\n")
@given(st.binary(max_size=2048))
def test_both_git_command_paths_preserve_interior_bytes(payload):
    """Sentinel bytes keep the client's intentional outer strip separate from transport."""
    original = b"[" + payload + b"]"
    text = original.decode("utf-8", "surrogateescape")
    with TemporaryDirectory() as folder:
        client = GitClient(Path(folder))
        for timeout in (None, 30.0):
            output = client.run(("cat",), input_text=text, timeout_s=timeout)
            assert output.encode("utf-8", "surrogateescape") == original


# Fixes: 53b336925
@pytest.mark.unit
@settings(max_examples=20, deadline=None)
@given(st.integers(0, 12), st.integers(1, 12))
def test_download_failure_prevents_queued_downloads_from_starting(before, after):
    """With a single consumer there can be no transfer already running beside the failed one."""
    keys = [f"set/{i:03}" for i in range(before + after + 1)]
    client = Mock()
    contents = [{"Key": key, "ETag": key, "Size": 1} for key in keys]
    client.get_paginator.return_value.paginate.return_value = [{"Contents": contents}]
    started = []

    def download(bucket, key, filename, **options):
        started.append(key)
        if key == keys[before]:
            raise OSError("transfer failed")
        Path(filename).write_bytes(b"x")

    client.download_file.side_effect = download
    prefix = S3PrefixFiles("s3://bucket/set", client, (OSError,))
    with (
        TemporaryDirectory() as folder,
        patch("reef.artifact.sources.S3_DOWNLOAD_THREADS", 1),
        pytest.raises(ArtifactSourceError, match=keys[before]),
    ):
        prefix.copy_into(Path(folder))
    assert started == keys[: before + 1]


@pytest.mark.unit
@settings(max_examples=25, deadline=None)
@given(st.lists(st.binary(max_size=200), min_size=1, max_size=8))
def test_imported_tree_keeps_contents_after_source_changes(blobs):
    with TemporaryDirectory() as folder:
        paths = {f"sub folder/{i}.bin": data for i, data in enumerate(blobs)}
        source, target = Path(folder) / "source dir", Path(folder) / "copy"
        (source / "sub folder").mkdir(parents=True)
        for name, content in paths.items():
            (source / name).write_bytes(content)
        target.mkdir()
        FileReader().open(source.as_uri()).copy_into(target)
        for name, content in paths.items():
            (source / name).write_bytes(content + b"!")
        assert {
            path.relative_to(target).as_posix(): path.read_bytes() for path in target.rglob("*") if path.is_file()
        } == paths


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
