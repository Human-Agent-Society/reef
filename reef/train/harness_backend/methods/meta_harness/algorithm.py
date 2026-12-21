"""Training: one Meta-Harness step, a proposal of one complete harness tree from the whole search history.

Each job gives one proposer model the search so far, read from
the scenario's history: the seed and every tree the method proposed, each with
its files, its parent, what the proposer said about it, its outcome and its
scores on the evaluation tasks; excerpts of the records of those runs; and the
parts of the adapter's tree. The text of the job's training request is an
instruction that the proposer reads. The reply names any candidate as its parent and
returns one complete tree. The job checks that tree and leaves it in
``workspace.harness`` as the candidate. A refused reply (invalid, or a
tree the history holds) leaves the head unchanged, so the job skips.

The history holds the search (``population``). ``state/attempts.jsonl`` holds what the
history cannot: the replies that proposed no candidate.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from reef.core.config import config_option
from reef.core.plugins import PluginConfigError, PluginSettings
from reef.core.prompts import untrusted_text
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.adapters.parts import TreeLayout
from reef.harness.tree.tree import HarnessTree
from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob, Services
from reef.train.harness_backend.methods.meta_harness.excerpts import run_excerpts
from reef.train.harness_backend.methods.meta_harness.population import member_json, search_population, uncommitted
from reef.train.harness_backend.methods.meta_harness.proposal import fixed_files, parse_proposal
from reef.train.harness_backend.workspace import Workspace

#: ``full_history`` branches from any candidate; ``incumbent_only``, the greedy control, from the served one.
MODES = ("full_history", "incumbent_only")
#: The method's file in ``state/``: one JSON line per refused reply, with the reason.
ATTEMPTS_FILE = "attempts.jsonl"
#: How many of the latest such replies a prompt shows.
RECENT_ATTEMPTS = 5
SYSTEM_PROMPT = Path(__file__).with_name("system_prompt.md").read_text(encoding="utf-8").strip()
PROPOSAL_PROMPT = Path(__file__).with_name("proposal_prompt.md").read_text(encoding="utf-8").strip()


@dataclass(frozen=True)
class MetaHarnessSettings(PluginSettings):
    """The config of ``MetaHarness``, from ``evolution.method.config``.

    Values: ``mode`` is one of ``MODES``. ``model`` names an
    ``harness.models`` binding and is never ``served``. ``components`` are
    distinct parts of the adapter's tree, empty for every part.
    ``max_files`` ≥ 1, ``max_runs`` ≥ 0 and ``run_chars`` ≥ 1 bound one
    proposal and one prompt.
    Purpose: ``MetaHarness.from_config`` parses it, and the method reads it
    in each job.
    """

    mode: str = config_option(
        "full_history", help="full_history branches from any candidate; incumbent_only from the served one."
    )
    model: str = config_option("proposer", help="The harness.models binding that proposes; never the served model.")
    components: tuple[str, ...] = config_option(
        (), help="The parts of the tree a proposal may change; none means every part."
    )
    max_files: int = config_option(32, help="The most files of one proposed tree.")
    max_runs: int = config_option(16, help="The most evaluation runs whose records one prompt shows.")
    run_chars: int = config_option(4000, help="The most characters one prompt shows of one run's records.")

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if not self.model.strip() or self.model == "served":
            raise ValueError("model must name an harness.models binding: the served model never proposes its harness")
        if len(set(self.components)) != len(self.components):
            raise ValueError("components must not repeat a part")
        for label, value, least in (
            ("max_files", self.max_files, 1),
            ("max_runs", self.max_runs, 0),
            ("run_chars", self.run_chars, 1),
        ):
            if value < least:
                raise ValueError(f"{label} must be at least {least}")


class MetaHarness(HarnessAlgorithm):
    """Propose one complete tree per job from the whole search history.

    Values: ``settings`` is the method's config.
    Purpose: a recipe names it as ``evolution.method: meta_harness``; the
    backend calls ``run`` once per job.
    """

    def __init__(self, settings: MetaHarnessSettings | None = None) -> None:
        self.settings = MetaHarnessSettings() if settings is None else settings

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls(MetaHarnessSettings.parse(config, plugin_class=cls))

    @classmethod
    def check_recipe(
        cls, config: Mapping[str, Any], descriptor: AdapterDescriptor, evaluation: EvaluationSettings
    ) -> None:
        """Refuse a config that ``MetaHarnessSettings`` refuses, and ``components`` that name a part the adapter's
        tree does not have. The ``model`` of the config names an entry of the deployment's ``harness.models``,
        which ``run`` checks when a job runs."""
        settings = MetaHarnessSettings.parse(config, plugin_class=cls)
        layout = descriptor.layout
        unsupported = [part for part in settings.components if part not in layout.parts]
        if unsupported:
            raise PluginConfigError(
                f"evolution.method.config.components names {', '.join(unsupported)}, not a part of the "
                f"{descriptor.name} tree: {', '.join(layout.parts)}"
            )

    def run(self, job: HarnessJob) -> None:
        workspace, services, settings = job.workspace, job.services, self.settings

        # 1. Refuse a deployment that the search cannot run on: a part to change that the adapter's tree does
        #    not have, and a proposer model that the deployment does not declare. The recipe refuses the first at
        #    startup (``check_recipe``); a job started before that check is refused here.
        host = workspace.host()
        layout = get_adapter(str(host["adapter"])).layout
        parts = settings.components or tuple(layout.parts)
        unsupported = [part for part in parts if part not in layout.parts]
        if unsupported:
            raise ValueError(f"the {host['adapter']} harness tree has no parts {unsupported}")
        if settings.model not in services.models:
            raise ValueError(
                f"the Meta-Harness proposer model {settings.model!r} is not declared under harness.models; "
                "the harness under test must not propose its own improvements"
            )

        # 2. Read the population from the history: the candidates that a proposal may branch from, each with its
        #    outcome and its runs on the job's evaluation tasks. full_history takes the seed and every tree that
        #    the method proposed; incumbent_only takes the head tree alone.
        history = workspace.history()
        head = workspace.tree().checksum()
        tasks = workspace.tasks()
        members = search_population(
            history, head, workspace.step, tasks, incumbent_only=settings.mode == "incumbent_only"
        )

        # 3. Write the search state that the proposer reads: each member with its files and scores, excerpts of
        #    the records of their runs, the latest refused replies, and the text of the job's training request as
        #    the instruction. What a prompt shows of the runs is the concern of the samples service; the reason
        #    it stays here is in excerpts.py.
        task_ids = {task: f"t{number}" for number, task in enumerate(tasks, start=1)}
        search_state: dict[str, Any] = {
            "mode": settings.mode,
            "adapter": host["adapter"],
            "config_targets": host["config_targets"],
            "parts": host["parts"],
            "evolvable_parts": list(parts),
            "max_files": settings.max_files,
            "served_candidate_id": head,
            "evaluation_tasks": {task_id: task for task, task_id in task_ids.items()},
            "population": [member_json(member, task_ids) for member in members],
            "runs": run_excerpts(history, members, task_ids, max_runs=settings.max_runs, run_chars=settings.run_chars),
            "attempts": read_attempts(workspace)[-RECENT_ATTEMPTS:],
        }
        request = workspace.request()
        if request is not None:
            search_state["instruction"] = request.text
        state_json = json.dumps(search_state, indent=2, sort_keys=True, ensure_ascii=False)

        # 4. Ask the proposer model once for one complete tree.
        reply = services.models[settings.model].chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{PROPOSAL_PROMPT}\n\n{untrusted_text(state_json, 'search state')}"},
            ]
        )

        # 5. Read the reply and check its tree: the parent is a member, the tree changes only the parts that a
        #    proposal may change, it passes the adapter's check, and the history does not hold it. A refused
        #    reply joins state/attempts.jsonl and leaves the head tree, so the job skips.
        try:
            proposal = parse_proposal(reply)
            parent = next((member for member in members if member.record.tree == proposal["parent_id"]), None)
            if parent is None:
                raise ValueError(f"parent_id must name a candidate of the population ({settings.mode} mode)")
            tree = self.checked_tree(proposal["files"], parent.tree, layout, parts, services)
            # The head is a committed tree of the history, so a reply that returns it repeats a candidate too.
            if any(
                record.tree == tree.checksum() and not uncommitted(record, workspace.step)
                for record in history.candidates.values()
            ):
                raise ValueError(f"the tree repeats candidate {tree.checksum()}")
        except ValueError as exc:
            append_attempt(workspace, {"step": workspace.step, "status": "refused", "error": str(exc)})
            workspace.write_output(
                f"The proposer's reply was refused: {exc}", {"status": "refused", "error": str(exc)}
            )
            return

        # 6. Leave the tree in harness/ as the job's candidate, with what the proposer said. The history keeps
        #    the notes with the candidate, and the next jobs read them back as the member's parent, hypothesis
        #    and changes.
        workspace.write_tree(tree)
        notes = {
            "status": "proposed",
            "parent_id": parent.record.tree,
            "hypothesis": proposal["hypothesis"],
            "changes": proposal["changes"],
        }
        summary = f"Hypothesis: {proposal['hypothesis']}\nChanges: {proposal['changes']}\nParent: {parent.record.tree}"
        workspace.write_output(summary, notes)

    def checked_tree(
        self,
        files: Mapping[str, Any],
        parent: HarnessTree,
        layout: TreeLayout,
        parts: Sequence[str],
        services: Services,
    ) -> HarnessTree:
        """The proposed tree when it passes the adapter's validation and changes only files of ``parts`` of
        ``parent``; ``ValueError`` otherwise."""
        tree = HarnessTree(dict(files))
        if len(tree.files) > self.settings.max_files:
            raise ValueError(f"the tree holds {len(tree.files)} files; max_files is {self.settings.max_files}")
        if fixed_files(tree, layout, parts) != fixed_files(parent, layout, parts):
            raise ValueError(f"a proposal may change only the files of the parts {list(parts)}")
        validation = services.check(tree)
        if not validation.passed:
            raise ValueError(f"the tree fails validation: {validation.message()}")
        return tree


def read_attempts(workspace: Workspace) -> list[dict[str, Any]]:
    """Every reply that proposed no candidate, oldest first, from ``state/``."""
    path = workspace.state / ATTEMPTS_FILE
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_attempt(workspace: Workspace, attempt: Mapping[str, Any]) -> None:
    """Add one reply that proposed no candidate to ``state/``."""
    with (workspace.state / ATTEMPTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(attempt), sort_keys=True) + "\n")


__all__ = ["MODES", "MetaHarness", "MetaHarnessSettings"]
