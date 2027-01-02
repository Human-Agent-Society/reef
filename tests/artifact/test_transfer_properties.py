"""Git transport and blob round trips through local processes."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.git_client import GitClient
from reef.artifact.sources import S3PrefixFiles
from reef.control.operations.data_transfer import S3Writer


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


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.binary(max_size=512), st.binary(max_size=512), st.booleans())
@example(b"", b"second", False)
def test_staging_s3_files_requires_the_etag_listed_for_each_key(first, second, reverse):
    from hashlib import sha256
    from io import BytesIO

    from botocore.exceptions import ClientError

    from reef.artifact.sources import SourceChangedError

    client = Mock()
    listed = {"a.jsonl": ("set/./a.jsonl", '"old"', first), "b.jsonl": ("set/b.jsonl", '"new"', second)}
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": key, "ETag": tag}]} for key, tag, _ in listed.values()
    ]
    source = S3PrefixFiles("s3://bucket/set", client, (ClientError,))
    paths = list(reversed(listed)) if reverse else list(listed)
    with TemporaryDirectory() as root:
        folder = Path(root)
        for code in ("404", "412", "NoSuchKey", "PreconditionFailed", "SlowDown"):
            client.get_object.side_effect = ClientError({"Error": {"Code": code}}, "GetObject")
            with pytest.raises(ArtifactSourceError if code == "SlowDown" else SourceChangedError):
                source.stage_files(folder, paths)
            key, tag, _ = listed[paths[0]]
            client.get_object.assert_called_once_with(Bucket="bucket", Key=key, IfMatch=tag)
            assert not list(folder.iterdir())
            client.get_object.reset_mock()

        bodies = [BytesIO(listed[path][2]) for path in paths]
        client.get_object.side_effect = [{"Body": body} for body in bodies]
        digests = source.stage_files(folder, paths)
        assert digests == {name: sha256(data).hexdigest() for name, (_, _, data) in listed.items()}
        for request, path, body in zip(client.get_object.call_args_list, paths, bodies, strict=True):
            key, tag, data = listed[path]
            assert request.kwargs == {"Bucket": "bucket", "Key": key, "IfMatch": tag}
            assert body.closed and (folder / path).read_bytes() == data


@pytest.mark.property
@settings(deadline=None)
@given(
    st.text(st.characters(exclude_characters="/", exclude_categories=["Cs"]), min_size=1).filter(
        lambda name: name not in (".", "..")
    ),
    st.sampled_from(["", "exports/", "a?b/", "a#b/", "a%23b/"]),
)
@example("run#3.tar.gz", "exports/")
@example("run?3.tar.gz", "exports/")
@example("run%233.tar.gz", "")
def test_an_export_to_s3_writes_the_object_that_the_reader_of_its_uri_finds(name, folder):
    objects = {}
    client = Mock()
    client.upload_file.side_effect = lambda file, bucket, key: objects.update({(bucket, key): Path(file).read_bytes()})

    def listed(**query):
        found = [key for bucket, key in objects if bucket == query["Bucket"] and key.startswith(query["Prefix"])]
        return [{"Contents": [{"Key": key, "ETag": "tag"} for key in found]}]

    client.get_paginator.return_value.paginate.side_effect = listed
    boto3 = SimpleNamespace(Session=lambda: SimpleNamespace(client=lambda *args, **kwargs: client))
    with TemporaryDirectory() as root, patch.dict("sys.modules", boto3=boto3):
        archive = Path(root) / "archive"
        archive.write_bytes(b"data")
        S3Writer().write(f"s3://bucket/{folder}{name}", archive)
    assert objects == {("bucket", f"{folder}{name}"): b"data"}
    assert S3PrefixFiles(f"s3://bucket/{folder}", client, ()).paths() == (name,)
