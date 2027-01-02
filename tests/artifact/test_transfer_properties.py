"""Git transport and blob round trips through local processes."""

from io import BytesIO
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

    from botocore.exceptions import ClientError

    from reef.artifact.sources import SourceChangedError

    client = Mock()
    listed = {"a.jsonl": ("set/./a.jsonl", '"old"', first), "b.jsonl": ("set/b.jsonl", '"new"', second)}
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": key, "ETag": tag, "Size": len(data)}]} for key, tag, data in listed.values()
    ]
    source = S3PrefixFiles("s3://bucket/set", client, (ClientError,))
    paths = list(reversed(listed)) if reverse else list(listed)
    with TemporaryDirectory() as root:
        folder = Path(root)
        for code in ("404", "412", "NoSuchKey", "PreconditionFailed", "SlowDown"):
            client.get_object.side_effect = ClientError({"Error": {"Code": code}}, "GetObject")
            with pytest.raises(ArtifactSourceError if code == "SlowDown" else SourceChangedError):
                source.stage_files(folder, paths)
            # The objects are read at once, so the second request can start before the first one fails.
            wanted = [{"Bucket": "bucket", "Key": key, "IfMatch": tag} for key, tag, _ in listed.values()]
            requests = [request.kwargs for request in client.get_object.call_args_list]
            assert 1 <= len(requests) <= 2 and all(request in wanted for request in requests)
            assert not list(folder.iterdir())
            client.get_object.reset_mock()

        bodies = {key: BytesIO(data) for key, _, data in listed.values()}
        client.get_object.side_effect = lambda **request: {"Body": bodies[request["Key"]]}
        digests = source.stage_files(folder, paths)
        assert digests == {name: sha256(data).hexdigest() for name, (_, _, data) in listed.items()}
        requests = {request.kwargs["Key"]: request.kwargs for request in client.get_object.call_args_list}
        assert client.get_object.call_count == len(listed)
        for path, (key, tag, data) in listed.items():
            assert requests[key] == {"Bucket": "bucket", "Key": key, "IfMatch": tag}
            assert bodies[key].closed and (folder / path).read_bytes() == data


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    st.dictionaries(
        st.sampled_from(["a.jsonl", "b.jsonl", "sub/c", "weights.bin"]), st.binary(max_size=64), min_size=1
    ),
    st.data(),
)
def test_staging_a_directory_copies_the_chosen_files_only_and_refuses_one_that_changes(contents, data):
    from hashlib import sha256

    from reef.artifact.sources import DirectorySource, SourceChangedError, write_hashed

    chosen = data.draw(st.lists(st.sampled_from(sorted(contents)), unique=True))
    # A writer replaces ``changed`` right after the copy of ``copied``, which is that file or a later one.
    changed = data.draw(st.sampled_from([None, *chosen]))
    copied = None if changed is None else data.draw(st.sampled_from(chosen[chosen.index(changed) :]))

    def write_then_change(chunks, target):
        digest = write_hashed(chunks, target)
        if copied is not None and target == folder / copied:
            (source / changed).write_bytes(contents[changed] + b"more")
        return digest

    with TemporaryDirectory() as root:
        source, folder = Path(root) / "source", Path(root) / "staged"
        folder.mkdir()
        for path, value in contents.items():
            (source / path).parent.mkdir(parents=True, exist_ok=True)
            (source / path).write_bytes(value)
        files = DirectorySource(source, source_version="", link=False)
        with patch("reef.artifact.sources.write_hashed", write_then_change):
            if changed is not None:
                with pytest.raises(SourceChangedError):
                    files.stage_files(folder, chosen)
                return
            digests = files.stage_files(folder, chosen)
        staged = {
            path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()
        }
    assert staged == {path: contents[path] for path in chosen}
    assert digests == {path: sha256(contents[path]).hexdigest() for path in chosen}


def test_staging_s3_files_reads_as_many_objects_at_once_as_it_has_threads():
    from threading import Barrier

    from reef.artifact.sources import S3_DOWNLOAD_THREADS

    # No request answers before all threads have sent one.
    together = Barrier(S3_DOWNLOAD_THREADS, timeout=20)
    client = Mock()
    names = [f"{number}.jsonl" for number in range(2 * S3_DOWNLOAD_THREADS)]
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": f"set/{name}", "ETag": name, "Size": len(f"set/{name}")} for name in names]}
    ]

    def get_object(**request):
        together.wait()
        return {"Body": BytesIO(request["Key"].encode())}

    client.get_object.side_effect = get_object
    with TemporaryDirectory() as root:
        digests = S3PrefixFiles("s3://bucket/set", client, ()).stage_files(Path(root), names)
        assert {path.name: path.read_text() for path in Path(root).iterdir()} == {
            name: f"set/{name}" for name in names
        }
    assert digests.keys() == set(names)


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
