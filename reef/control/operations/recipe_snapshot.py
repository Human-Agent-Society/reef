"""Read a trainer's last committed public procedure without a Control process."""

from __future__ import annotations

import time

from reef.control.dispatcher import Dispatcher
from reef.control.operations.tasks import opened_task_store
from reef.control.trainers.pipeline_decisions import RECIPE_STATE_STORE_NAME
from reef.core.errors import ScenarioNotFoundError
from reef.core.recipe_commands import RecipeCommandResult, RecipeRevision, RecipeSnapshot
from reef.protocol.base import JsonValue
from reef.storage.scenario.store import recipe_sha256
from reef.storage.sql.scenario.recipe_journal import read_journal
from reef.storage.sql.scenario.tasks import SQLTaskStore


def read_entry(dispatcher: Dispatcher, scenario: str, component: str | None, key: str) -> dict[str, JsonValue] | None:
    """Look up one internal document without opening the journal as a client-visible task store."""
    if dispatcher.registry.was_deleted(scenario):
        raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
    if component is not None and (not component or "/" in component):
        raise ValueError("invalid recipe component")
    name = RECIPE_STATE_STORE_NAME if component is None else f"{component}/{RECIPE_STATE_STORE_NAME}"
    with opened_task_store(dispatcher, scenario, name) as store:
        if not isinstance(store, SQLTaskStore):
            return None
        return read_journal(store, key)


def read_command_receipt(
    dispatcher: Dispatcher, scenario: str, command_id: str, component: str | None = None
) -> RecipeCommandResult | None:
    """Check for an applied command if Control may have exited before acknowledging its claim."""
    receipt = read_entry(dispatcher, scenario, component, command_id)
    return RecipeCommandResult.from_json(receipt) if receipt is not None else None


def read_snapshot(dispatcher: Dispatcher, scenario: str, component: str | None = None) -> dict[str, JsonValue] | None:
    """Return a snapshot with its version and time. A lease change makes it stale until Control reloads it."""
    snapshot = read_entry(dispatcher, scenario, component, "snapshot")
    if snapshot is None:
        return None
    revision = RecipeRevision.from_json(snapshot)
    if revision.recipe_sha256 != recipe_sha256(dispatcher.settings.stored_settings(scenario).recipe):
        return None
    epoch = snapshot["epoch"]
    lease = dispatcher.coordination.control_lease.current()
    stale = lease is None or lease.number != epoch or lease.expires_at <= time.time()
    return RecipeSnapshot(revision, stale).to_json()
