"""Read and validate the checkpoint catalog, save intent and completed-save receipt.

Only the catalog knows how to reconstruct an interrupted writer's asset set. In
particular a later driver can run without a critic or with a different save cadence.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef.storage.durable_files import read_json
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    EXPORT_ONLY,
    INTENT_FILE,
    RECORDS_DIRECTORY,
    CheckpointStorageError,
    checkpoint_record_path,
    megatron_iteration_path,
)

Inventory = tuple[list[dict[str, Any]], list[str]]


def same_checkpoint_state(left: object, right: object) -> bool:
    """Compare the values as written to disk. Python equality conflates True, 1 and 1.0."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def same_save(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Only older catalogs without scheduler metadata can omit a null schedule."""
    if any("scheduler_samples" in item and "schedule_state" not in item for item in (left, right)):
        return False
    fields = ("job_id", "rollout_id", "has_optimizer_state", "schedule_state", "reward", "publication")
    return all(same_checkpoint_state(left.get(key), right.get(key)) for key in fields)


def publication_step(record: Mapping[str, object]) -> int | None:
    """The job step pinned until the caller durably publishes or explicitly abandons the export."""
    if "publication" not in record:
        if "publication_result" in record:
            raise CheckpointStorageError("publication result has no checkpoint step")
        return None
    publication = record["publication"]
    # Only an overlapping task job has a cursor, and older records have none.
    if (
        not isinstance(publication, Mapping)
        or set(publication) - {"rollout_cursor"} != {"step", "metrics", "objective", "algorithm_state"}
        or not isinstance(publication.get("rollout_cursor", {}), Mapping)
    ):
        raise CheckpointStorageError("invalid checkpoint publication metadata")
    step = publication["step"]
    if type(step) is not int or step < 1:
        raise CheckpointStorageError("invalid checkpoint publication step")
    if "publication_result" not in record:
        return step
    if record["publication_result"] not in ("acknowledged", "abandoned"):
        raise CheckpointStorageError("invalid checkpoint publication result")
    return None


def validate_identity(job_id: object, rollout_id: object) -> None:
    if (
        type(rollout_id) is not int
        or rollout_id < 0
        or not isinstance(job_id, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id)
    ):
        raise CheckpointStorageError("checkpoint record has invalid identity")


def check_assets(assets: Sequence[Path]) -> None:
    """Require the directory of every asset that a save wrote."""
    for path in assets:
        if path.is_symlink() or not path.is_dir():
            raise CheckpointStorageError(f"checkpoint asset is missing or unsafe: {path}")


def finite_or_none(value: float | None) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


class CheckpointCatalog:
    """Paths for one save root, plus read-only checks shared by admission, publication and recovery.

    The HF template and actor root are absolute paths resolved by the store. The caller
    retains the storage lock across any read, decision and subsequent write.
    """

    def __init__(self, hf_template: str, megatron_root: Path) -> None:
        self.hf_template = hf_template
        self.hf_root = Path(hf_template).parent
        self.megatron_root = megatron_root
        self.root = self.hf_root.parent
        self.meta_root = self.root / ".reef-retention"
        self.records_root = self.root / RECORDS_DIRECTORY
        self.intent_path = self.root / INTENT_FILE
        self.receipt_path = self.meta_root / "saved.json"

    def pair_paths(self, rollout_id: int) -> tuple[Path, Path]:
        """The recovery pair: the HF export and the actor Megatron checkpoint.

        These two always exist for a COMPLETE record (the recovery-pair
        invariant); the critic asset is additional and tracked by
        ``CheckpointStorage.asset_paths``.
        """
        hf = Path(self.hf_template.format(rollout_id=rollout_id))
        return hf, megatron_iteration_path(self.megatron_root, rollout_id)

    def completed_record(self, job_id: str, rollout_id: int) -> dict[str, Any] | None:
        """Return the job's published record, rejecting a conflicting owner or rollout."""
        path = checkpoint_record_path(self.root, rollout_id)
        if (
            self.meta_root.is_symlink()
            or self.records_root.is_symlink()
            or path.is_symlink()
            or (path.exists() and not path.is_file())
        ):
            raise CheckpointStorageError(f"checkpoint record is unsafe: {path}")
        record = read_json(path)
        if record is None:
            return None
        self.validate_record(record)
        if (record["job_id"], record["rollout_id"], record["status"]) != (job_id, rollout_id, "COMPLETE"):
            raise CheckpointStorageError(f"checkpoint record has the wrong owner or rollout: {path}")
        return record

    def receipt_assets(self, receipt: Mapping[str, Any]) -> tuple[Path, ...]:
        """The export, the actor and any critic that the interrupted save wrote.

        This driver can train without that critic, or save it on another cadence. Only the receipt says which
        roles the earlier driver saved.
        """
        assets = receipt.get("assets")
        if not isinstance(assets, dict):
            raise CheckpointStorageError("invalid checkpoint save receipt assets")
        try:
            return self.intent_assets({"rollout_id": receipt["rollout_id"], "assets": list(assets)})
        except CheckpointStorageError as exc:
            raise CheckpointStorageError("checkpoint assets disagree with the save receipt") from exc

    def read_save_receipt(self) -> dict[str, Any] | None:
        """Read a completed save without substituting the recovering driver's settings."""
        if self.receipt_path.is_symlink():
            raise CheckpointStorageError("unsafe checkpoint save receipt")
        receipt = read_json(self.receipt_path)
        if receipt is not None:
            validate_identity(receipt.get("job_id"), receipt.get("rollout_id"))
            if (
                not isinstance(receipt.get("has_optimizer_state"), bool)
                or "schedule_state" not in receipt
                or "reward" not in receipt
                or (receipt["reward"] is not None and finite_or_none(receipt["reward"]) is None)
                or "publication_result" in receipt
            ):
                raise CheckpointStorageError("invalid checkpoint save receipt")
            publication_step(receipt)
        return receipt

    def read_pending_intent(self) -> dict[str, Any] | None:
        """Return the validated active pre-save intent, or ``None`` when no intent journal exists."""
        if self.meta_root.is_symlink() or self.intent_path.is_symlink():
            raise CheckpointStorageError("unsafe checkpoint save intent")
        intent = read_json(self.intent_path)
        if intent is None:
            return None
        self.validate_intent(intent)
        return intent

    def validate_intent(self, intent: Mapping[str, Any]) -> None:
        """Validate the schema, identity, reward, optimizer flag, and asset paths of a save intent."""
        if intent.get("version") != 1:
            raise CheckpointStorageError("unsupported checkpoint save intent")
        validate_identity(intent.get("job_id"), intent.get("rollout_id"))
        if not isinstance(intent.get("has_optimizer_state"), bool):
            raise CheckpointStorageError("checkpoint save intent has invalid has_optimizer_state")
        if intent.get("reward") is not None and finite_or_none(intent.get("reward")) is None:
            raise CheckpointStorageError("checkpoint save intent has invalid reward")
        if "publication_result" in intent:
            raise CheckpointStorageError("a save intent cannot acknowledge publication")
        publication_step(intent)
        self.intent_assets(intent)

    def intent_assets(self, intent: Mapping[str, Any]) -> tuple[Path, ...]:
        """Resolve the export, actor, and optional critic paths named by a save intent."""
        rollout_id = intent["rollout_id"]
        raw_assets = intent.get("assets")
        if not isinstance(raw_assets, list) or not all(isinstance(name, str) and name for name in raw_assets):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        if len(raw_assets) != len(set(raw_assets)):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        if any(Path(name).is_absolute() or ".." in Path(name).parts for name in raw_assets):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        pair = self.pair_paths(rollout_id)
        resolved = tuple(self.root / name for name in raw_assets)
        if any(path not in resolved for path in pair):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        critics = tuple(path for path in resolved if path not in pair)
        if len(critics) > 1 or any(
            path.name != pair[1].name
            or path.parent.is_symlink()
            or path.parent.resolve().parent != self.root
            or path.parent.resolve() in {self.hf_root, self.megatron_root}
            for path in critics
        ):
            raise CheckpointStorageError("checkpoint assets disagree with the save intent")
        return (*pair, *critics)

    def records(self, *, allow_deleting: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
        records: list[dict[str, Any]] = []
        errors: list[str] = []
        for path in sorted(self.records_root.glob("*.json")):
            try:
                if (record := read_json(path)) is None:
                    continue
                self.validate_record(record, deleting=allow_deleting and record.get("status") == "DELETING")
                if path != checkpoint_record_path(self.root, int(record["rollout_id"])):
                    raise CheckpointStorageError("checkpoint record has non-canonical identity")
                records.append(record)
            except (CheckpointStorageError, OSError, ValueError) as exc:
                errors.append(f"invalid checkpoint catalog record {path.name}: {exc}")
        return records, errors

    def validate_record(self, record: Mapping[str, Any], *, deleting: bool = False) -> None:
        if record.get("version") != 1 or record.get("status") not in {"COMPLETE", "DELETING"}:
            raise CheckpointStorageError("unsupported checkpoint record")
        rollout_id, job_id = record.get("rollout_id"), record.get("job_id")
        validate_identity(job_id, rollout_id)
        size = record.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise CheckpointStorageError("checkpoint record has invalid byte count")
        if record.get("reward") is not None and finite_or_none(record.get("reward")) is None:
            raise CheckpointStorageError("checkpoint record has invalid reward")
        # Records written before the field existed have none.
        if not isinstance(record.get("has_optimizer_state", False), bool):
            raise CheckpointStorageError("checkpoint record has invalid has_optimizer_state")
        if publication_step(record) is not None and deleting:
            raise CheckpointStorageError("cannot delete a checkpoint pending publication")
        if deleting != (record["status"] == "DELETING"):
            raise CheckpointStorageError("checkpoint record status mismatch")
        assets: tuple[Path, ...] = self.pair_paths(int(record["rollout_id"]))
        if EXPORT_ONLY in record:
            counts = record.get("scheduler_samples")
            if (
                record[EXPORT_ONLY] is not True
                or not isinstance(counts, Mapping)
                or set(counts) != {self.megatron_root.name}
                or type(counts[self.megatron_root.name]) is not int
                or record.get("has_optimizer_state") is not False
                or record.get("assets") != [str(assets[0].relative_to(self.root))]
            ):
                raise CheckpointStorageError("checkpoint record has an invalid export-only checkpoint")
            assets = assets[:1]
        if not deleting and any(path.is_symlink() or not path.is_dir() for path in assets):
            raise CheckpointStorageError("checkpoint record has missing or symlinked asset")
