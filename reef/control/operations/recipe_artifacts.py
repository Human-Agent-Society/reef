"""How the scripts of a recipe round read, import and propose artifacts (RFC #2370 §5).

``read_tree`` gives the files of an artifact of the scenario's file component, such as a harness, and the parts that its
tree takes. ``import_artifact`` stores a whole tree that ``src`` wrote as a new artifact of that component, beside the
artifact chain, as an artifact import does (``ArtifactChanges.publish_import``). It activates nothing and moves no
training start.

``propose`` adds an artifact to the candidates of the round, and the round loop serves only a candidate. A round cannot
ask a person for a review. So ``propose`` refuses an artifact whose reviewed parts differ from those of the active
artifact (``unreviewed_changes``). What made the artifact does not matter: an import, or a training that the
activation rule held back.

An import has a ``key``. The new artifact's ID follows from the run and the key, and its
``"import"`` commit keeps the fingerprint of the request as the ``version`` of the files' source. The one commit makes
the artifact and keeps the fingerprint, so a call that stopped leaves both or neither. The scenario keeps the commit, so
a repeat finds the artifact also in a later round.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Mapping
from pathlib import Path

from reef.artifact.artifact import Artifact, ArtifactNotFoundError
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import harness_descriptor
from reef.control.operations.recipe_actions import ActionConflictError, action_key, permitted_run
from reef.control.operations.recipe_rounds import open_round, require_phase, scenario_runs
from reef.control.recipe.round_store import fingerprint_of
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshot_files import component_files
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.http.records import ROUND_SOURCE_PREFIX
from reef.evaluation.activation import AlwaysActivate
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.tree import require_text as require_file_text
from reef.harness.tree.validate import validate_tree
from reef.protocol.base import JsonValue, require_text

#: The name of the action in ``permissions.actions``.
IMPORT_ARTIFACT = "import_artifact"
#: The most bytes of the files of one import: the UTF-8 bytes of their paths and texts.
MAX_TREE_BYTES = 16 * 1024 * 1024


def file_component(current: Scenario) -> str:
    """The component of ``current`` whose artifacts are file trees; ``ArtifactNotFoundError`` when it has none."""
    component = current.components.files_component
    if component is None:
        raise ArtifactNotFoundError(f"scenario {current.name!r} has no component whose artifacts are files")
    return component


def read_tree(dispatcher: Dispatcher, credential: RoundCredential, artifact_id: str) -> dict[str, JsonValue]:
    """The files of the artifact ``artifact_id`` of the scenario's file component, and the facts of its tree:
    ``{artifact_id, files, adapter, parts, config_targets}`` (``AdapterDescriptor.tree_facts``).

    ``files`` maps each path to its text, as the artifact stores them. ``ArtifactNotFoundError`` for an artifact that
    the component does not list. The files are read after the scenario's lock is free, since the read can fetch them.
    """
    with dispatcher.lifecycle.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
        current = dispatcher.lifecycle.registry.require(credential.scenario)
        component = file_component(current)
        _, snapshot = current.resolve_artifact(artifact_id, component)
    # Every way into the component checks that its files are UTF-8 text, so the read leaves none out.
    files = component_files(current.components, snapshot, component)
    return {"artifact_id": artifact_id, "files": dict(files), **harness_descriptor(current).tree_facts()}


def import_artifact(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Store the files of ``body`` as a new artifact of the component that the recipe trains; answer
    ``{artifact_id}``.

    ``body`` is ``{key, files, parent_artifact_id}``. ``files`` maps each path of the whole tree to its text, of at
    most ``MAX_TREE_BYTES`` in all. ``parent_artifact_id`` is the artifact of the component that the files were edited
    from: the new artifact lists it as its parent, so it also needs from a person's machine what the parent needs
    (``required_by``). The new snapshot binds the other components' artifacts of the active selection.

    A repeat with the same fingerprint answers the artifact, and one with another fingerprint raises
    ``ActionConflictError``. ``ValueError`` names every problem of a tree that the adapter refuses
    (``validate_tree``); nothing is written then. The tree is checked and written to a local directory while the
    scenario's lock is free. The commit then checks the round and the key again, in one hold of the lock.
    """
    permitted_run(dispatcher, credential, IMPORT_ARTIFACT)
    if set(body) != {"key", "files", "parent_artifact_id"}:
        raise ValueError("an import takes key, files and parent_artifact_id")
    key = action_key(body["key"])
    parent = require_text(body["parent_artifact_id"], "parent_artifact_id")
    files = body["files"]
    if not isinstance(files, dict):
        raise ValueError("files is an object of each file's path and its text")
    texts = {path: require_file_text(path, text) for path, text in files.items()}
    size = sum(len(path.encode()) + len(text.encode()) for path, text in texts.items())
    if size > MAX_TREE_BYTES:
        raise RequestStatusError(
            f"the files of an import hold at most {MAX_TREE_BYTES} bytes, and these hold {size}",
            code="limit_exceeded",
            status=413,
            max_body_bytes=MAX_TREE_BYTES,
        )
    tree = HarnessTree(texts)
    fingerprint = fingerprint_of({"key": key, "files": dict(tree.files), "parent_artifact_id": parent})
    source = f"{ROUND_SOURCE_PREFIX}{credential.run_id}:{key}"
    # The form of every new artifact's ID. The run ID is unique, so no other run gives this ID.
    artifact_id = f"artifact:{hashlib.sha256(source.encode()).hexdigest()[:32]}"

    def _imported_before(current: Scenario) -> bool:
        """Whether the run imported this request; ``ActionConflictError`` when it used the key for another one."""
        row = next((row for row in current.artifact_catalog.artifacts() if row["artifact_id"] == artifact_id), None)
        if row is not None and row["source"]["version"] != fingerprint:
            raise ActionConflictError(f"the run used the key {key!r} for another import")
        return row is not None

    with dispatcher.lifecycle.registry.lock_for(credential.scenario):
        run = permitted_run(dispatcher, credential, IMPORT_ARTIFACT)
        current = dispatcher.lifecycle.registry.require(credential.scenario)
        if _imported_before(current):
            return {"artifact_id": artifact_id}
        component = file_component(current)
        if run.target != component:
            raise ValueError(f"an import makes a {component} artifact; the recipe trains {run.target}")
        # A component without a layout takes no import.
        current.components.import_target(component)
        listed = current.artifact_catalog.artifacts()
        if not any((row["artifact_id"], row["component"]) == (parent, component) for row in listed):
            raise ArtifactNotFoundError(f"scenario {current.name!r} has no {component} artifact {parent!r}")
        descriptor = harness_descriptor(current)
    validation = validate_tree(tree, descriptor)
    if not validation.passed:
        raise ValueError(f"the tree fails validation: {validation.message()}")
    with tempfile.TemporaryDirectory(prefix="reef-round-import-") as work:
        directory = Path(work) / "tree"
        tree.write(directory)
        with dispatcher.lifecycle.registry.lock_for(credential.scenario):
            # The round can close, and another call with the key can import, while the lock was free.
            permitted_run(dispatcher, credential, IMPORT_ARTIFACT)
            if not _imported_before(dispatcher.lifecycle.registry.require(credential.scenario)):
                dispatcher.artifacts.publish_import(
                    credential.scenario,
                    Artifact.local(directory, artifact_id=artifact_id),
                    component,
                    source={"uri": source, "version": fingerprint},
                    parent_artifact_id=parent,
                )
    return {"artifact_id": artifact_id}


def propose(dispatcher: Dispatcher, credential: RoundCredential, artifact_id: str) -> dict[str, JsonValue]:
    """Add the artifact ``artifact_id`` to the candidates of the round, and answer the round. A repeat of a candidate
    changes nothing.

    ``ArtifactNotFoundError`` for an artifact that the scenario does not list, and ``ValueError`` for one of another
    component than the recipe trains, or for a file artifact of which ``unreviewed_changes`` names a part. The files
    are read while the scenario's lock is free. The candidate is written in a hold of the lock that finds the round
    still open and the same artifact serving, so an activation meanwhile makes ``propose`` compare again.
    """
    # The artifact that served when the files were compared; None before the first comparison.
    compared: tuple[str | None] | None = None
    while True:
        with dispatcher.lifecycle.registry.lock_for(credential.scenario):
            rounds, record = open_round(dispatcher, credential)
            require_phase(credential, "src", "propose a candidate")
            if artifact_id in record.candidates:
                return record.document()
            current = dispatcher.lifecycle.registry.require(credential.scenario)
            listed = current.artifact_catalog.artifacts()
            row = next((row for row in listed if row["artifact_id"] == artifact_id), None)
            if row is None:
                raise ArtifactNotFoundError(f"scenario {credential.scenario!r} has no artifact {artifact_id!r}")
            run = scenario_runs(dispatcher, credential.scenario).running()
            if run is not None and row["component"] not in (None, run.target):
                raise ValueError(
                    f"artifact {artifact_id} is a {row['component']} artifact; the recipe trains {run.target}"
                )
            component = current.components.files_component
            if component is None or row["component"] != component:
                # An artifact without files, such as model weights, has no reviewed part.
                return rounds.propose(record, artifact_id).document()
            serving = current.artifact_status()[component]["active"]
            if compared == (serving,):
                return rounds.propose(record, artifact_id).document()
            before = None if serving is None else current.resolve_artifact(serving, component)[1]
            after = current.resolve_artifact(artifact_id, component)[1]
        waiting = unreviewed_changes(current, component, before, after)
        if waiting:
            raise ValueError(
                f"artifact {artifact_id} changes {', '.join(waiting)} of the active artifact: such a change waits for a "
                "person's review, and a round cannot ask for a review yet"
            )
        compared = (serving,)


def unreviewed_changes(current: Scenario, component: str, before: Artifact | None, after: Artifact) -> list[str]:
    """The names of the reviewed parts of which ``component``'s files in the snapshot ``after`` add, change or remove a
    file of those in ``before``, or of an empty tree when ``before`` is None; sorted. It reads the files of both.

    The reviewed parts are each part of the adapter's tree with ``review: true``, whatever the activation rule, and
    the ``review_kinds`` of the scenario's ``always`` rule.
    """
    layout, rule = harness_descriptor(current).layout, current.activation_rule
    reviewed = {name for name, part in layout.parts.items() if part.review}
    if isinstance(rule, AlwaysActivate):
        reviewed |= rule.review_kinds
    old = HarnessTree({} if before is None else component_files(current.components, before, component))
    changes = old.diff(HarnessTree(component_files(current.components, after, component))).changes
    return sorted(reviewed & set(layout.part_names(changes).values()))


__all__ = ["MAX_TREE_BYTES", "import_artifact", "propose", "read_tree"]
