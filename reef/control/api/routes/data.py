"""HTTP routes of a data owner's items (RFC #1028), under ``/reef/namespaces/{owner}/data``, of its deleted items,
under ``/reef/namespaces/{owner}/deleted-items``, and of its collections (RFC #1312), under
``/reef/namespaces/{owner}/collections``.

``reef.control.operations.data`` and ``reef.control.operations.collections`` handle each route; this module reads the request and writes the response.
"""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.data_access import DataAccess
from reef.control.operations.collections import (
    add_to_scenario,
    delete_collection,
    hold_set,
    list_collections,
    list_holders,
    list_holds,
    read_collection,
    release_set,
    save_collection,
)
from reef.control.operations.data import (
    FILTER_FIELDS,
    DataWrite,
    count_items,
    create_items,
    create_trajectory_items,
    delete_item,
    delete_items,
    group_items,
    jsonl_trajectories,
    parsed_metadata,
    parsed_set_instances,
    query_items,
    read_item,
    read_items,
    repair_sync,
    requested_filter,
    update_item_lists,
    update_items,
)
from reef.control.operations.data_sets import (
    create_stored_set,
    delete_stored_set,
    deleted_listing,
    purge_item,
    read_stored_set,
    restore_items,
    set_listing,
    update_stored_set,
)
from reef.control.operations.data_tasks import (
    create_task_items,
    create_task_references,
    replace_task_item,
    replace_task_reference,
)
from reef.control.operations.data_transfer import (
    ItemArchive,
    item_archive,
    referenced_item,
    start_transfer,
    transfer_status,
)
from reef.control.operations.item_ends import ItemEnds
from reef.control.operations.tasks import DEFAULT_MAX_TASK_ARCHIVE_BYTES
from reef.core.errors import RequestStatusError
from reef.core.http.auth import signed_download_url
from reef.core.http.payload import query_int, read_body, read_object
from reef.core.http.public import HOLD_ROUTES
from reef.core.http.web import add_public_route, attachment_header
from reef.core.work.data import DATA_SYNC_QUEUE, INSTANCE_ID_PATTERN, MAX_QUERY_LIMIT
from reef.protocol.samples import FILES_DIGEST_PATTERN

#: The content types of a task archive.
TASK_ARCHIVE_TYPES = frozenset({"application/gzip", "application/x-gzip"})
#: The content type of a create or a replace of task items by reference to the files in the task file store.
TASK_REFERENCE_TYPE = "application/json"
#: The content types of a JSON Lines upload of trajectories: one ATIF document a line.
TRAJECTORY_LINES_TYPES = frozenset({"application/x-ndjson", "application/jsonl"})
#: The bytes read from the body at a time.
CHUNK_BYTES = 1024 * 1024
#: The most bytes of a create body, JSON or JSON Lines: 1000 trajectories of an ATIF upload before RFC #1028.
MAX_CREATE_BYTES = 10 * 1024 * 1024
#: A strong quoted validator binding a stored set incarnation ID and positive integer revision.
VALIDATOR_ETAG_PATTERN = re.compile(r'"([^":]+):([1-9][0-9]*)"')
#: A strong quoted validator holding one token: a hold generation or an item's digest.
GENERATION_ETAG_PATTERN = re.compile(r'"([^"]+)"')
#: An idempotency key: 1 to 256 printable ASCII characters.
IDEMPOTENCY_KEY_PATTERN = re.compile(r"[ -~]{1,256}")


def parse_if_match_validator(header: str | None) -> tuple[str, int] | None:
    """Parse an ``If-Match`` header holding one strong quoted ``"<instance_id>:<revision>"`` validator.

    Return None when ``header`` is None, or ``(instance_id, revision)`` when ``instance_id`` matches
    ``INSTANCE_ID_PATTERN`` and ``revision`` is a positive integer without a leading zero. Raise ``ValueError`` for
    weak tags, unquoted values, revision-only tags, zero, negative numbers, leading zeros, empty strings, wildcards,
    or multiple tokens."""
    if header is None:
        return None
    match = VALIDATOR_ETAG_PATTERN.fullmatch(header.strip())
    if match is None or not INSTANCE_ID_PATTERN.fullmatch(match.group(1)):
        raise ValueError('If-Match must be a single strong quoted "<instance_id>:<revision>" validator')
    return match.group(1), int(match.group(2))


def parse_if_match_generation(header: str | None) -> str | None:
    """Parse an ``If-Match`` header holding one strong quoted ``"<generation>"`` validator.

    Return None when ``header`` is None, or the generation string when it matches ``INSTANCE_ID_PATTERN``. Raise
    ``ValueError`` for weak tags, unquoted values, empty strings, wildcards, or multiple tokens."""
    if header is None:
        return None
    match = GENERATION_ETAG_PATTERN.fullmatch(header.strip())
    if match is None or not INSTANCE_ID_PATTERN.fullmatch(match.group(1)):
        raise ValueError('If-Match must be a single strong quoted "<generation>" validator')
    return match.group(1)


def checked_digest(value: str, name: str) -> str:
    """``value`` when it is an item's digest, 64 lowercase hexadecimal digits; else a ``ValueError`` that names
    ``name``."""
    if not FILES_DIGEST_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be the digest of an item, 64 lowercase hexadecimal digits")
    return value


def parse_if_match_digest(headers: Sequence[str]) -> str | None:
    """The digest of the ``If-Match`` headers ``headers`` of a request: one strong quoted ``"<digest>"`` validator, or
    None without a header. Raise ``ValueError`` for several headers or tokens, a wildcard, a weak tag or another
    value."""
    if not headers:
        return None
    match = GENERATION_ETAG_PATTERN.fullmatch(headers[0].strip())
    if len(headers) > 1 or match is None:
        raise ValueError('If-Match must be a single strong quoted "<digest>" validator')
    return checked_digest(match.group(1), "If-Match")


def digest_etag(digest: str) -> dict[str, str]:
    """The ``ETag`` header of an item or a download with the content ``digest``."""
    return {"ETag": f'"{digest}"'}


def idempotency_key(request: web.Request) -> str | None:
    """The ``Idempotency-Key`` header of ``request``, or None without one. Raise ``ValueError`` for more than one
    header or a key that ``IDEMPOTENCY_KEY_PATTERN`` refuses."""
    keys = request.headers.getall("Idempotency-Key", [])
    if not keys:
        return None
    if len(keys) > 1 or not IDEMPOTENCY_KEY_PATTERN.fullmatch(keys[0]):
        raise ValueError("Idempotency-Key must be one header of 1 to 256 printable ASCII characters")
    return keys[0]


def download_seconds(request: web.Request) -> int:
    """The life of a signed download URL that ``request`` asks for: ``expires_in`` seconds, one hour by default."""
    return query_int(request, "expires_in", 3600)


async def archive_response(
    request: web.Request, data: DataAccess, archive: Callable[[Path], ItemArchive]
) -> web.StreamResponse:
    """The file that ``archive`` writes into the new temporary directory that it gets, as a download in chunks.
    ``archive`` runs in a worker thread (``item_archive``). The ``ETag`` is the item's digest. The directory is removed
    after the last chunk."""
    with data.temporary.directory() as work:
        made = await asyncio.to_thread(archive, work)
        file = made.file
        response = web.StreamResponse(
            headers={
                "Content-Type": made.media_type,
                **attachment_header(made.name),
                **digest_etag(made.digest),
            }
        )
        response.content_length = file.stat().st_size
        if request.method == "HEAD":
            return response
        await response.prepare(request)
        with file.open("rb") as source:
            while chunk := await asyncio.to_thread(source.read, CHUNK_BYTES):
                await response.write(chunk)
        await response.write_eof()
    return response


async def write_body_file(request: web.Request, path: Path, max_bytes: int) -> None:
    """Write the body of ``request`` to the file ``path``, in chunks; HTTP 413 for a body of more than ``max_bytes``.

    The body goes to a file, not to memory, so ``max_bytes`` bounds disk use.
    """
    size = 0
    with path.open("wb") as file:
        async for chunk in request.content.iter_chunked(CHUNK_BYTES):
            size += len(chunk)
            if size > max_bytes:
                raise RequestStatusError(
                    "upload exceeds size limit", code="limit_exceeded", status=413, max_body_bytes=max_bytes
                )
            file.write(chunk)


async def run_on_body_archive(
    request: web.Request, data: DataAccess, archive_name: str, max_bytes: int, operation: Callable[[Path], DataWrite]
) -> DataWrite:
    """Write the body of ``request`` to the file ``archive_name`` in a new temporary directory, then return
    ``operation(path of that file)``, which runs in a worker thread. The directory is removed in all cases.

    HTTP 413 for a body of more than ``max_bytes`` (``write_body_file``). The worker thread cannot be stopped. So
    when the request is cancelled after the worker starts, the worker removes the directory when it ends. When the
    request is cancelled before the worker starts, the worker does not run, and this function removes the directory.
    """
    work = ExitStack()
    archive = work.enter_context(data.temporary.directory()) / archive_name
    try:
        await write_body_file(request, archive, max_bytes)
    except BaseException:
        work.close()
        raise
    lock = threading.Lock()
    state = {"started": False, "aborted": False}

    def runner() -> DataWrite:
        with lock:
            if state["aborted"]:
                # The request was cancelled, so nothing reads this result.
                return DataWrite({})
            state["started"] = True
        try:
            return operation(archive)
        finally:
            work.close()

    try:
        return await asyncio.to_thread(runner)
    except BaseException:
        with lock:
            should_cleanup = not state["started"]
            if should_cleanup:
                state["aborted"] = True
        if should_cleanup:
            work.close()
        raise


def register_data_routes(
    app: web.Application,
    *,
    request_handling: RequestHandling,
    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES,
) -> None:
    """Register the data routes. ``max_task_archive_bytes`` is ``data.max_task_archive_bytes``: the most bytes of the
    body of a task archive.

    aiohttp tries the routes in the order of registration. An item ID can hold '/', so a path with an item ID also
    matches the transfer and set paths. Thus the routes of one item come after all other routes under the data
    prefix."""
    data = request_handling.dispatcher.data
    syncs = ItemEnds(data.queue, DATA_SYNC_QUEUE)
    register_item_routes(app, data, syncs, max_task_archive_bytes)
    register_transfer_routes(app, data)
    register_set_routes(app, data)
    register_one_item_routes(app, data, syncs)
    register_deleted_item_routes(app, data, syncs)
    register_collection_routes(app, data, syncs)
    register_hold_routes(app, data, syncs)


def register_item_routes(app: web.Application, data: DataAccess, syncs: ItemEnds, max_task_archive_bytes: int) -> None:
    """The routes that create, query and change many items of a data owner: ``POST`` and ``GET`` on the data prefix,
    the trajectory and task uploads, the replace of a task's files and the metadata updates."""

    async def create(request: web.Request) -> web.Response:
        body = await read_object(request.clone(client_max_size=MAX_CREATE_BYTES))
        write = await asyncio.to_thread(create_items, data, request.match_info["owner"], body)
        return web.json_response(await write.answer(syncs), status=201)

    async def query(request: web.Request) -> web.Response:
        content = query_int(request, "content", 0)
        if content not in (0, 1):
            raise web.HTTPBadRequest(text="content must be 0 or 1")
        fields = {key: request.query[key] for key in FILTER_FIELDS if key in request.query}
        listing = await asyncio.to_thread(
            query_items,
            data,
            request.match_info["owner"],
            requested_filter(fields),
            after=query_int(request, "after", 0),
            limit=query_int(request, "limit", MAX_QUERY_LIMIT),
            content=content == 1,
            before=query_int(request, "before", 0) or None,
            max_bytes=query_int(request, "max_bytes", 0) if "max_bytes" in request.query else None,
        )
        return web.json_response(listing)

    async def read(request: web.Request) -> web.Response:
        body = await read_object(request)
        return web.json_response(await asyncio.to_thread(read_items, data, request.match_info["owner"], body))

    async def count(request: web.Request) -> web.Response:
        body = await read_object(request)
        return web.json_response(await asyncio.to_thread(count_items, data, request.match_info["owner"], body))

    async def create_trajectories(request: web.Request) -> web.Response:
        if request.content_type not in TRAJECTORY_LINES_TYPES:
            raise web.HTTPUnsupportedMediaType(
                text="trajectory items come as JSON Lines with Content-Type application/x-ndjson"
            )
        metadata = parsed_metadata(request.query.get("metadata"))
        set_instances = parsed_set_instances(request.query.get("set_instances"))
        body = await read_body(request.clone(client_max_size=MAX_CREATE_BYTES))
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise web.HTTPBadRequest(text=f"the JSON Lines body is not UTF-8: {exc}") from None
        owner = request.match_info["owner"]

        def create() -> DataWrite:
            # str.splitlines also splits on U+2028 and similar separators, which JSON leaves unescaped in strings.
            documents = [
                (item_id, document)
                for item_id, document, characters in jsonl_trajectories([("the body", text.split("\n"))])
            ]
            return create_trajectory_items(data, owner, documents, metadata, set_instances=set_instances)

        write = await asyncio.to_thread(create)
        return web.json_response(await write.answer(syncs), status=201)

    async def create_tasks(request: web.Request) -> web.Response:
        """Create task items from a tar.gz of task directories, or by reference to the files in the task file store."""
        owner = request.match_info["owner"]
        if request.content_type == TASK_REFERENCE_TYPE:
            body = await read_object(request.clone(client_max_size=MAX_CREATE_BYTES))
            write = await asyncio.to_thread(create_task_references, data, owner, body)
            return web.json_response(await write.answer(syncs), status=201)
        if request.content_type not in TASK_ARCHIVE_TYPES:
            raise web.HTTPUnsupportedMediaType(
                text="task items come as a tar.gz archive with Content-Type application/gzip, or as references with"
                " Content-Type application/json"
            )
        metadata = parsed_metadata(request.query.get("metadata"))
        set_instances = parsed_set_instances(request.query.get("set_instances"))
        write = await run_on_body_archive(
            request,
            data,
            "tasks.tar.gz",
            max_task_archive_bytes,
            lambda archive: create_task_items(data, owner, archive, metadata, set_instances=set_instances),
        )
        return web.json_response(await write.answer(syncs), status=201)

    async def replace_task(request: web.Request) -> web.Response:
        """Replace a task item's files with the task directory of a tar.gz body (RFC #1359), or by reference to the
        files in the task file store; with ``If-Match``, only while the item has that digest (RFC #1557)."""
        owner, item_id = request.match_info["owner"], request.match_info["item_id"]
        expected = parse_if_match_digest(request.headers.getall("If-Match", ()))
        if request.content_type == TASK_REFERENCE_TYPE:
            body = await read_object(request)
            write = await asyncio.to_thread(
                replace_task_reference, data, owner, item_id, body, expected_digest=expected
            )
            receipt = await write.answer(syncs)
            return web.json_response(receipt, headers=digest_etag(receipt["item"]["digest"]))
        if request.content_type not in TASK_ARCHIVE_TYPES:
            raise web.HTTPUnsupportedMediaType(
                text="a task's files come as a tar.gz archive with Content-Type application/gzip, or as a reference"
                " with Content-Type application/json"
            )
        write = await run_on_body_archive(
            request,
            data,
            "task.tar.gz",
            max_task_archive_bytes,
            lambda archive: replace_task_item(data, owner, item_id, archive, expected_digest=expected),
        )
        receipt = await write.answer(syncs)
        return web.json_response(receipt, headers=digest_etag(receipt["item"]["digest"]))

    async def sync(request: web.Request) -> web.Response:
        body = await read_object(request)
        receipt = await asyncio.to_thread(repair_sync, data, request.match_info["owner"], body)
        return web.json_response(receipt, status=202)

    async def update(request: web.Request) -> web.Response:
        body = await read_object(request)
        write = await asyncio.to_thread(update_items, data, request.match_info["owner"], body)
        return web.json_response(await write.answer(syncs))

    async def update_lists(request: web.Request) -> web.Response:
        body = await read_object(request)
        write = await asyncio.to_thread(update_item_lists, data, request.match_info["owner"], body)
        return web.json_response(await write.answer(syncs))

    async def delete_many(request: web.Request) -> web.Response:
        body = await read_object(request)
        write = await asyncio.to_thread(delete_items, data, request.match_info["owner"], body)
        return web.json_response(await write.answer(syncs))

    add_public_route(app, "data.post_create", create)
    add_public_route(app, "data.get_query", query)
    add_public_route(app, "data.post_read", read)
    add_public_route(app, "data.post_count", count)
    add_public_route(app, "data.post_sync", sync)
    add_public_route(app, "data.post_create_trajectories", create_trajectories)
    add_public_route(app, "data.post_create_tasks", create_tasks)
    add_public_route(app, "data.put_replace_task", replace_task)
    add_public_route(app, "data.post_update", update)
    add_public_route(app, "data.post_update_lists", update_lists)
    add_public_route(app, "data.post_delete", delete_many)


def register_transfer_routes(app: web.Application, data: DataAccess) -> None:
    """The routes of a data import or export: start one, and read its status."""

    async def start(request: web.Request) -> web.Response:
        body = await read_object(request)
        segment = request.match_info["transfer"]
        status = await asyncio.to_thread(
            start_transfer, data, request.match_info["owner"], segment, body, key=idempotency_key(request)
        )
        return web.json_response(status, status=202)

    async def transfer(request: web.Request) -> web.Response:
        status = await asyncio.to_thread(
            transfer_status,
            data,
            request.match_info["owner"],
            request.match_info["transfer"],
            request.match_info["transfer_id"],
        )
        return web.json_response(status, headers={"Cache-Control": "no-store"})

    add_public_route(app, "data.post_start", start)
    add_public_route(app, "data.get_transfer", transfer)


def register_set_routes(app: web.Application, data: DataAccess) -> None:
    """The routes of the groups of items and of the stored sets (benchmarks and trajectory sets)."""

    async def groups(request: web.Request) -> web.Response:
        listing = await asyncio.to_thread(
            group_items,
            data,
            request.match_info["owner"],
            kind=request.query.get("kind") or None,
            key=request.match_info["key"],
            scenario=request.query.get("scenario") or None,
            before=query_int(request, "before", 0) or None,
            limit=query_int(request, "limit", MAX_QUERY_LIMIT),
        )
        return web.json_response(listing)

    async def sets(request: web.Request) -> web.Response:
        owner, kind = request.match_info["owner"], request.match_info["kind"]
        if request.method == "POST":
            body = await read_object(request)
            made, created, etag = await asyncio.to_thread(create_stored_set, data, owner, kind, body)
            return web.json_response(made, status=201 if created else 200, headers={"ETag": etag})
        if "before" in request.query or "before_name" in request.query:
            raise web.HTTPBadRequest(
                text="the set listing is in name order: give the next_name of a page as after_name"
            )
        listing = await asyncio.to_thread(
            set_listing,
            data,
            owner,
            kind=kind,
            scenario=request.query.get("scenario") or None,
            names=request.query.getall("name", []),
            source_key=request.query.get("source_key") or None,
            after_name=request.query.get("after_name") or None,
            limit=query_int(request, "limit", MAX_QUERY_LIMIT),
        )
        return web.json_response(listing)

    async def stored_set(request: web.Request) -> web.Response:
        """Read, update, or delete one stored set, by the method."""
        names = (request.match_info["owner"], request.match_info["kind"], request.match_info["name"])
        if request.method in ("PUT", "DELETE"):
            headers = request.headers.getall("If-Match", ())
            if len(headers) > 1:
                raise ValueError('If-Match must be a single strong quoted "<instance_id>:<revision>" validator')
            validator = parse_if_match_validator(headers[0] if headers else None)
            expected_instance_id, expected_revision = (None, None) if validator is None else validator
            if request.method == "PUT":
                body = await read_object(request)
                result, etag = await asyncio.to_thread(
                    update_stored_set,
                    data,
                    *names,
                    body,
                    expected_revision=expected_revision,
                    expected_instance_id=expected_instance_id,
                )
                return web.json_response(result, headers={"ETag": etag})
            result = await asyncio.to_thread(
                delete_stored_set,
                data,
                *names,
                expected_revision=expected_revision,
                expected_instance_id=expected_instance_id,
            )
            return web.json_response(result)
        result, etag = await asyncio.to_thread(read_stored_set, data, *names)
        return web.json_response(result, headers={"ETag": etag})

    add_public_route(app, "data.get_groups", groups)
    add_public_route(app, "data.get_sets", sets)
    add_public_route(app, "data.post_sets", sets)
    add_public_route(app, "data.get_stored_set", stored_set, head=False)
    add_public_route(app, "data.put_stored_set", stored_set)
    add_public_route(app, "data.delete_stored_set", stored_set)


def register_one_item_routes(app: web.Application, data: DataAccess, syncs: ItemEnds) -> None:
    """The routes of one item, by its ID: download its content, read it, and delete it."""

    async def archive(request: web.Request) -> web.StreamResponse:
        """A task's files as tar.gz, or another item's content as JSON; with ``signed=1``, a signed URL of it. With
        ``digest``, only while the item has that digest: the signature covers it, so the URL checks it again."""
        owner, item_id = request.match_info["owner"], request.match_info["item_id"]
        # An empty digest is refused too: the signature does not cover it, and it would check nothing.
        expected = checked_digest(request.query["digest"], "digest") if "digest" in request.query else None
        if request.query.get("signed") == "1":
            url, expires_at = signed_download_url(request, download_seconds(request))
            if expected is not None:
                await asyncio.to_thread(
                    referenced_item, data, owner, item_id, reference=True, expected_digest=expected
                )
            return web.json_response({"url": url, "expires_at": expires_at})
        return await archive_response(
            request,
            data,
            lambda work: item_archive(data, owner, item_id, work, reference=True, expected_digest=expected),
        )

    async def read(request: web.Request) -> web.Response:
        item = await asyncio.to_thread(
            read_item,
            data,
            request.match_info["owner"],
            request.match_info["item_id"],
            reference=request.query.get("reference") == "1",
        )
        return web.json_response(item, headers=digest_etag(item["digest"]))

    async def delete(request: web.Request) -> web.Response:
        write = await asyncio.to_thread(delete_item, data, request.match_info["owner"], request.match_info["item_id"])
        return web.json_response(await write.answer(syncs))

    add_public_route(app, "data.get_archive", archive)
    add_public_route(app, "data.get_item", read)
    add_public_route(app, "data.delete_item", delete)


def register_deleted_item_routes(app: web.Application, data: DataAccess, syncs: ItemEnds) -> None:
    """The routes of the deleted items of a data owner: list, restore and purge them."""

    async def deleted(request: web.Request) -> web.Response:
        listing = await asyncio.to_thread(
            deleted_listing,
            data,
            request.match_info["owner"],
            kind=request.query.get("kind") or None,
            before=query_int(request, "before", 0) or None,
            limit=query_int(request, "limit", MAX_QUERY_LIMIT),
        )
        return web.json_response(listing)

    async def restore(request: web.Request) -> web.Response:
        body = await read_object(request)
        write = await asyncio.to_thread(restore_items, data, request.match_info["owner"], body)
        return web.json_response(await write.answer(syncs))

    async def purge(request: web.Request) -> web.Response:
        receipt = await asyncio.to_thread(purge_item, data, request.match_info["owner"], request.match_info["item_id"])
        return web.json_response(receipt)

    add_public_route(app, "data.get_deleted", deleted)
    add_public_route(app, "data.post_restore", restore)
    add_public_route(app, "data.delete_purge", purge)


def register_collection_routes(app: web.Application, data: DataAccess, syncs: ItemEnds) -> None:
    """The routes of the collections of a data owner: list, store, read and delete them, and add one to a scenario."""

    async def collections(request: web.Request) -> web.Response:
        return web.json_response(
            await asyncio.to_thread(
                list_collections, data, request.match_info["owner"], counts=request.query.get("counts") == "true"
            )
        )

    async def collection(request: web.Request) -> web.Response:
        """Store, read or delete one collection, by the method."""
        owner, name = request.match_info["owner"], request.match_info["name"]
        if request.method == "PUT":
            body = await read_object(request)
            write = await asyncio.to_thread(save_collection, data, owner, name, body)
            return web.json_response(await write.answer(syncs))
        if request.method == "GET":
            revision = request.query.get("revision") == "true"
            return web.json_response(await asyncio.to_thread(read_collection, data, owner, name, revision=revision))
        return web.json_response(await asyncio.to_thread(delete_collection, data, owner, name))

    async def collection_scenarios(request: web.Request) -> web.Response:
        body = await read_object(request)
        write = await asyncio.to_thread(
            add_to_scenario, data, request.match_info["owner"], request.match_info["name"], body
        )
        return web.json_response(await write.answer(syncs))

    add_public_route(app, "data.get_collections", collections)
    add_public_route(app, "data.put_collection", collection)
    add_public_route(app, "data.get_collection", collection, head=False)
    add_public_route(app, "data.delete_collection", collection)
    add_public_route(app, "data.post_collection_scenarios", collection_scenarios)


def register_hold_routes(app: web.Application, data: DataAccess, syncs: ItemEnds) -> None:
    """The routes of the benchmarks, trajectory sets and collections that a scenario holds: list the holds, hold a
    set or a collection, and end a hold. One more route lists the holds of one set or collection by all scenarios
    of the owner."""

    async def holds(request: web.Request) -> web.Response:
        owner, scenario = request.match_info["owner"], request.match_info["scenario"]
        kind = HOLD_ROUTES[request.match_info["sets"]]
        return web.json_response(await asyncio.to_thread(list_holds, data, owner, scenario, kind))

    async def hold(request: web.Request) -> web.Response:
        """Hold one benchmark, trajectory set or collection, or end its hold, by the method."""
        names = (
            request.match_info["owner"],
            request.match_info["scenario"],
            HOLD_ROUTES[request.match_info["sets"]],
            request.match_info["name"],
        )
        if request.method == "PUT":
            body = await read_object(request)
            write, etag = await asyncio.to_thread(hold_set, data, *names, body)
            return web.json_response(await write.answer(syncs), headers=None if etag is None else {"ETag": etag})
        if_match_headers = request.headers.getall("If-Match", ())
        if len(if_match_headers) > 1:
            raise ValueError('If-Match must be a single strong quoted "<generation>" validator')
        expected_generation = parse_if_match_generation(if_match_headers[0] if if_match_headers else None)
        split = request.query.get("split")
        write = await asyncio.to_thread(release_set, data, *names, split, expected_generation=expected_generation)
        return web.json_response(await write.answer(syncs))

    async def set_holds(request: web.Request) -> web.Response:
        """The holds of one set or collection by the scenarios of the owner, from the query ``kind`` and ``name``."""
        kind, name = request.query.get("kind", ""), request.query.get("name", "")
        return web.json_response(await asyncio.to_thread(list_holders, data, request.match_info["owner"], kind, name))

    add_public_route(app, "data.get_holds", holds)
    add_public_route(app, "data.put_hold", hold)
    add_public_route(app, "data.delete_hold", hold)
    add_public_route(app, "data.get_set_holds", set_holds)


__all__ = ["download_seconds", "register_data_routes"]
