"""Weight layouts, base models, pinned references and Reef adapter metadata."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from reef.protocol.artifact import WEIGHT_LAYOUTS, WeightLayout
from reef.protocol.base import ReefError

#: The directory of a snapshot in the ``"adapter"`` layout that holds its PEFT adapter.
ADAPTER_DIR = "adapter"


@dataclass(frozen=True)
class ArtifactFormat:
    """The weight files that each snapshot of a training component holds, which a serving runtime loads.

    ``layout`` is ``"full"``, a Hugging Face checkpoint at the snapshot's root,
    or ``"adapter"``, a PEFT adapter in the snapshot's ``adapter/`` directory
    (the layouts of ``WeightFiles``). ``adapter_rank`` is the adapter's
    positive LoRA rank, and ``adapter_target_modules`` the non-empty names of
    the modules it adapts in the serving engine's naming (``("all",)`` for
    every linear module); both are set exactly for ``"adapter"``. A training
    component declares the value (``TrainingComponent.artifact_format``), and
    the serving assembly reads it to configure the engines and to refuse a
    serving runtime that cannot load the snapshots.
    """

    layout: WeightLayout
    adapter_rank: int | None = None
    adapter_target_modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.layout not in WEIGHT_LAYOUTS:
            raise ValueError(f"ArtifactFormat.layout must be 'full' or 'adapter', got {self.layout!r}")
        if self.layout == "full":
            if self.adapter_rank is not None or self.adapter_target_modules:
                raise ValueError("a full-weight ArtifactFormat has no adapter rank or target modules")
            return
        rank = self.adapter_rank
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError(f"an adapter ArtifactFormat needs a positive int adapter_rank, got {rank!r}")
        modules = self.adapter_target_modules
        if (
            not isinstance(modules, tuple)
            or not modules
            or any(not isinstance(name, str) or not name for name in modules)
        ):
            raise ValueError("an adapter ArtifactFormat needs a non-empty tuple of module names")

    def to_dict(self) -> dict[str, Any]:
        """The value as a JSON object, which ``from_dict`` reads back to an equal value."""
        return {
            "layout": self.layout,
            "adapter_rank": self.adapter_rank,
            "adapter_target_modules": list(self.adapter_target_modules),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ArtifactFormat:
        """Read a ``to_dict`` value; raise ``ValueError`` for another shape."""
        if (
            not isinstance(value, Mapping)
            or "layout" not in value
            or set(value) - {"layout", "adapter_rank", "adapter_target_modules"}
        ):
            raise ValueError("a artifact format is an object of layout, adapter_rank and adapter_target_modules")
        modules = value.get("adapter_target_modules", ())
        if not isinstance(modules, (list, tuple)):
            raise ValueError("a artifact format's adapter_target_modules is a list of module names")
        return cls(value["layout"], value.get("adapter_rank"), tuple(modules))


#: The one file of a base root, at the root of the weight component.
BASE_FILE = "base.json"
#: The format marker of ``BASE_FILE``. A reader refuses a file with another marker.
BASE_FORMAT = "reef-base-root-1"
#: The input that names the base model. Every base root has it.
MODEL_INPUT = "model"


@dataclass(frozen=True)
class BaseRoot:
    """The content of ``BASE_FILE``: the inputs of the default start whose weights the artifact stands for.

    Values: ``inputs`` is a mapping from non-empty names to non-empty strings that holds ``MODEL_INPUT``, the base
    model. The other inputs are the settings that decide the untrained weights, as the training backend states them
    in ``TrainingBackendFacts.default_start_inputs``: for a LoRA its rank (``lora_rank``), for Slime also
    ``lora_alpha`` and ``lora_target_modules``, and for Tinker the service's base URL (``service``) when the
    deployment names one. The constructor raises ``ValueError`` for another value and keeps a read-only copy.

    Meaning: the weights of the artifact are the weights of ``model`` with no adapter. An untrained LoRA adapter
    changes no output of its base model, so the value also stands for the untrained adapter of those inputs.

    Operations: ``to_dict`` gives the JSON object ``{"format": BASE_FORMAT, "inputs": inputs}`` and ``from_dict``
    reads it back to an equal value. ``to_text`` is that object as the text of ``BASE_FILE``.
    ``check_inputs(configured)`` returns when ``inputs`` equal ``configured`` and raises ``ValueError`` otherwise.

    Purpose: ``read_base_root`` and ``base_root_of`` make the value from an artifact. The serving runtimes read it to
    serve the base model, and a training component's layout check compares it with its own default start.
    """

    inputs: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, Mapping):
            raise ValueError("a base root's inputs are a mapping of names to strings")
        for name, value in self.inputs.items():
            if not isinstance(name, str) or not name or not isinstance(value, str) or not value:
                raise ValueError(f"base root input {name!r} must map a non-empty name to a non-empty string")
        if MODEL_INPUT not in self.inputs:
            raise ValueError(f"a base root names its base model in the input {MODEL_INPUT!r}")
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))

    @property
    def model(self) -> str:
        """The base model, as the training backend's configuration names it."""
        return self.inputs[MODEL_INPUT]

    def to_dict(self) -> dict[str, object]:
        return {"format": BASE_FORMAT, "inputs": dict(self.inputs)}

    @classmethod
    def from_dict(cls, value: object) -> BaseRoot:
        """Read a ``to_dict`` value; ``ValueError`` for another shape or another format marker."""
        if not isinstance(value, Mapping) or set(value) != {"format", "inputs"}:
            raise ValueError(f"{BASE_FILE} is the object {{format, inputs}}")
        if value["format"] != BASE_FORMAT:
            raise ValueError(f"{BASE_FILE} has the format {value['format']!r}; this Reef reads {BASE_FORMAT!r}")
        return cls(value["inputs"])

    @classmethod
    def from_bytes(cls, data: bytes) -> BaseRoot:
        """Read the bytes of ``BASE_FILE``; ``ValueError`` when they are no ``to_dict`` value."""
        try:
            value = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{BASE_FILE} is no JSON object: {exc}") from exc
        return cls.from_dict(value)

    def to_text(self) -> str:
        """The text of ``BASE_FILE`` for this value, which ``from_bytes`` reads back."""
        return json.dumps(self.to_dict(), sort_keys=True) + "\n"

    def check_inputs(self, configured: Mapping[str, str]) -> None:
        """Raise ``ValueError`` unless ``inputs`` equal ``configured``, the inputs of a deployment's default start.

        The message names each input that differs, with both values.
        """
        differing = sorted(
            name for name in set(self.inputs) | set(configured) if self.inputs.get(name) != configured.get(name)
        )
        if differing:
            details = ", ".join(
                f"{name}: {self.inputs.get(name)!r}, not {configured.get(name)!r}" for name in differing
            )
            raise ValueError(
                f"the base root names another default start than this deployment's ({details}); it stands for the "
                "base model of the deployment that made it"
            )


#: The one file of a reference artifact: the Hugging Face revision whose files are the artifact's content.
REFERENCE_FILE = "hf-reference.json"
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class HuggingFaceRevision:
    """One commit of a Hugging Face model repo (RFC #995).

    Values: ``repo`` is ``org/name`` with both parts non-empty and no other ``/``; ``commit`` is a commit SHA of
    40 lowercase hex digits. A commit names fixed bytes, so the files of a value never change while the repo exists.
    Purpose: a reference import stores one in ``REFERENCE_FILE`` as ``{"uri": "hf://<repo>", "version": "<commit>"}``
    (``to_dict``); a consumer that needs the files reads it back with ``read_reference``.
    """

    repo: str
    commit: str

    def __post_init__(self) -> None:
        owner, separator, name = self.repo.partition("/")
        if not separator or not owner or not name or "/" in name:
            raise ValueError(f"a Hugging Face repo is org/name, got {self.repo!r}")
        if not COMMIT_SHA.fullmatch(self.commit):
            raise ValueError(f"a Hugging Face revision is a 40-digit commit SHA, got {self.commit!r}")

    @property
    def uri(self) -> str:
        return f"hf://{self.repo}@{self.commit}"

    @classmethod
    def parse(cls, uri: str) -> HuggingFaceRevision:
        """The revision ``hf://<repo>@<commit>`` names (``uri``); ``ValueError`` for another form."""
        repo, separator, commit = uri.removeprefix("hf://").rpartition("@")
        if not uri.startswith("hf://") or not separator:
            raise ValueError(f"a Hugging Face revision is hf://<repo>@<commit>, got {uri!r}")
        return cls(repo, commit)

    def to_dict(self) -> dict[str, str]:
        return {"uri": f"hf://{self.repo}", "version": self.commit}

    @classmethod
    def from_dict(cls, value: object) -> HuggingFaceRevision:
        """Read a ``to_dict`` value; ``ValueError`` for another shape."""
        if not isinstance(value, Mapping) or set(value) != {"uri", "version"}:
            raise ValueError(f"{REFERENCE_FILE} is the object {{uri, version}}")
        uri, version = value["uri"], value["version"]
        if not isinstance(uri, str) or not uri.startswith("hf://") or not isinstance(version, str):
            raise ValueError(f"{REFERENCE_FILE} names an hf:// repo and its commit")
        return cls(uri.removeprefix("hf://"), version)


#: Training metadata Reef writes beside the PEFT files. Loaders ignore files
#: they do not know, so an artifact carrying it still loads with plain
#: ``transformers`` + ``peft``.
ADAPTER_METADATA = "reef-adapter.json"
#: Increase this when a field changes meaning. A reader that does not know
#: the schema refuses the artifact instead of checking it against wrong rules.
METADATA_SCHEMA = 1


class AdapterArtifactError(ReefError):
    """An artifact does not carry a servable PEFT adapter."""


def adapter_metadata(document: object) -> Mapping[str, object]:
    """Read the schema marker before the artifact validator checks the files."""
    if not isinstance(document, Mapping):
        raise AdapterArtifactError(f"{ADAPTER_METADATA} must contain a JSON object")
    schema = document.get("schema")
    if schema != METADATA_SCHEMA:
        raise AdapterArtifactError(
            f"{ADAPTER_METADATA} declares schema {schema!r}, but this Reef understands {METADATA_SCHEMA}"
        )
    return document


def adapter_metadata_text(
    *,
    base_model: str,
    tokenizer: Mapping[str, str],
    peft: Mapping[str, object],
    dtype: str | None,
    rollout_id: int,
    files: Mapping[str, str],
) -> str:
    """Encode Reef training metadata with the checksums of the exported PEFT files."""
    metadata = {
        "schema": METADATA_SCHEMA,
        "base_model": {"name_or_path": base_model, "tokenizer": dict(tokenizer)},
        "peft": dict(peft),
        "dtype": dtype,
        "source": {"rollout_id": rollout_id},
        "files": dict(files),
    }
    return json.dumps(metadata, indent=2, sort_keys=True) + "\n"
