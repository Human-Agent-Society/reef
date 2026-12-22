"""Training: ACE's step, the Reflector, the Curator and the merge that grow the playbook from a job's runs.

ACE, Agentic Context Engineering (Zhang et al., arXiv 2510.04618), keeps a playbook of short lessons, called
bullets, in the context of the agent. The served agent is ACE's Generator: it reads the playbook in ``rules.md``,
which every session reads. In each job, each run (a trace with a score or a reply) gets two model calls. The
Reflector analyses the run and tags the bullets that applied as helpful, harmful or neutral. The Curator turns
the analysis into new bullets. Code, not a model, merges the result: it counts the tags, adds the new bullets,
and then removes the harmful bullets and the bullets past the cap.

``state/playbook.json`` holds the playbook (``reef.train.harness_backend.methods.ace.playbook``). Each job renders it into one marked block
of ``rules.md`` and keeps the rest of that file unchanged.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from reef.core.config import config_option
from reef.core.plugins import PluginConfigError, PluginSettings
from reef.core.prompts import untrusted_text
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.tree import TreePatch
from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob
from reef.train.harness_backend.methods.ace.playbook import Playbook, bullet_tags, merged, normalized, rules_with
from reef.train.harness_backend.methods.ace.traces import is_run, trace_text
from reef.train.harness_backend.workspace import Trace

PROMPTS_DIR = Path(__file__).with_name("prompts")
REFLECTOR_PROMPT = (PROMPTS_DIR / "reflector.md").read_text(encoding="utf-8")
CURATOR_PROMPT = (PROMPTS_DIR / "curator.md").read_text(encoding="utf-8")
PLAYBOOK_FILE = "playbook.json"
#: The file of the tree that holds the playbook's block: the rules that every session of the agent reads.
RULES_FILE = "rules.md"
#: The default sections of the playbook.
SECTIONS = ("Strategies and insights", "Code and commands", "Common mistakes to avoid", "Others")


@dataclass(frozen=True)
class ACESettings(PluginSettings):
    """The config of ``ACE``.

    Values: ``model`` is a non-empty name that ``ACE.run`` looks up in ``Services.models``: ``served`` or an
    ``harness.models`` entry. ``sections`` holds one or more names; each name is non-empty text on one line, with single spaces, and no
    two names are equal by ``normalized``. ``max_bullets`` ≥ 1 and ``prune_margin`` ≥ 1.
    ``max_traces_per_step`` ≥ 0, where 0 sets no limit.
    Purpose: ``ACE.from_config`` parses ``evolution.method.config`` into it; ``ACE.run`` reads it.
    """

    model: str = config_option("served", help="The model binding of the Reflector and the Curator.")
    sections: tuple[str, ...] = config_option(SECTIONS, help="The playbook's sections; each new bullet goes in one.")
    max_bullets: int = config_option(100, help="The most bullets that the playbook keeps.")
    prune_margin: int = config_option(
        2, help="Remove a bullet when its harmful count exceeds its helpful count by this many or more."
    )
    max_traces_per_step: int = config_option(
        0, help="The most runs (traces with a score or a reply) that one job reads. 0 sets no limit."
    )

    def __post_init__(self) -> None:
        sections = tuple(" ".join(section.split()) for section in self.sections)
        if not self.model.strip():
            raise ValueError("model must name a model binding: served or an harness.models entry")
        if not sections or not all(sections) or len({normalized(section) for section in sections}) < len(sections):
            raise ValueError("sections must be one or more names, each non-empty and different from the others")
        if self.max_bullets < 1 or self.prune_margin < 1:
            raise ValueError("max_bullets and prune_margin must be at least 1")
        if self.max_traces_per_step < 0:
            raise ValueError("max_traces_per_step must be at least 0 (0 sets no limit)")
        # Each name becomes one heading line of rules.md.
        object.__setattr__(self, "sections", sections)


class ACE(HarnessAlgorithm):
    """ACE's Reflector, Curator and merge as a harness method; the served agent is ACE's Generator.

    Values: ``settings`` is the parsed config.
    Purpose: a recipe names it as ``evolution.method: ace``, and the backend calls ``run`` once per job.
    A job reads the runs of its material, the traces with a score or a reply, in order and at most
    ``max_traces_per_step`` of them. For each run, the Reflector's tags add to the counts of the bullets, and the
    Curator's ``ADD`` operations add bullets. Then the job removes the harmful bullets and the bullets past the
    cap, writes ``state/playbook.json``, and renders the playbook into ``rules.md``. A Reflector reply that is not
    the asked JSON skips its run; a Curator reply that is not adds no bullet, but the run's tags still count. When
    the new tree fails ``services.check``, the job writes neither file. The job reads traces only: the text of a
    training request reaches neither the Reflector nor the Curator. The job's notes count what happened:

    ``traces``, ``runs``, ``read``
        The traces of the job's material, the runs among them, and the runs that the Reflector read.
    ``skipped``
        Each read run whose Reflector or Curator reply was not the asked JSON, as ``{trace, reason}``.
    ``helpful_tags``, ``harmful_tags``
        The counts that the reflections added.
    ``added``, ``duplicates``, ``refused``, ``ignored``
        The Curator's operations: new bullets; texts that a bullet has; texts with the shape of a credential or
        of an instruction override, or with a marker line of the playbook block; and operations that are not an
        ``ADD`` of text to a configured section.
    ``pruned``, ``capped``, ``bullets``
        The bullets removed for their harmful count, the bullets removed by the cap, and the bullets kept.
    """

    def __init__(self, settings: ACESettings) -> None:
        self.settings = settings

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls(ACESettings.parse(config, plugin_class=cls))

    @classmethod
    def check_recipe(
        cls, config: Mapping[str, Any], descriptor: AdapterDescriptor, evaluation: EvaluationSettings
    ) -> None:
        """Refuse an adapter whose tree takes no ``rules.md``, where ACE writes its playbook, and a config that
        ``ACESettings`` refuses. The ``model`` of the config is checked when a job runs: it names ``served`` or an
        entry of the deployment's ``harness.models``."""
        if descriptor.layout.locate(RULES_FILE) is None:
            raise PluginConfigError(
                f"ACE writes its playbook into {RULES_FILE}, and the {descriptor.name} harness tree takes no such "
                "file: set harness.adapter to an adapter whose tree has rules"
            )
        ACESettings.parse(config, plugin_class=cls)

    def run(self, job: HarnessJob) -> None:
        workspace, services = job.workspace, job.services
        settings = self.settings
        model = services.models[settings.model]

        # 1. Read the playbook that the last job left in state/. The first job starts with an empty playbook.
        path = workspace.state / PLAYBOOK_FILE
        playbook = Playbook.from_json(path.read_text(encoding="utf-8")) if path.is_file() else Playbook()

        # 2. Choose the runs that the job reads, in the order of the job's traces.
        #    Which trace is a run is the concern of the samples service, and the cap is the concern of the jobs
        #    stage. Both stay here. traces.py gives the reason for the first. The cap is the method's
        #    own setting: it counts runs, and no later job reads the runs past it. The sizes of the jobs stage
        #    (job_samples, buffer_size) count samples, and leave the samples past them for the next job.
        traces = workspace.traces()
        runs = [trace for trace in traces if is_run(trace)]
        read = runs[: settings.max_traces_per_step or len(runs)]

        # 3. Reflect on each run, then curate, one run after the other: each run reads the playbook as the runs
        #    before it left it. The Reflector's tags add to the counts of the bullets. The Curator's operations
        #    add bullets, and code decides which operations count (merged).
        counts: Counter[str] = Counter()
        skipped: list[dict[str, str]] = []
        for trace in read:
            reflection = self.reflect(model, playbook, trace)
            if reflection is None:
                skipped.append({"trace": trace.record, "reason": "the Reflector's reply is not the asked JSON"})
                continue
            tags = bullet_tags(reflection.get("bullet_tags", []), playbook)
            playbook = playbook.tagged(tags)
            counts.update(f"{tag}_tags" for tag in tags.values())
            operations = self.curate(model, playbook, reflection, trace)
            if operations is None:
                skipped.append({"trace": trace.record, "reason": "the Curator's reply is not the asked JSON"})
                continue
            playbook, outcomes = merged(playbook, operations, settings.sections, workspace.step)
            counts.update(outcomes)

        # 4. Refine the playbook once, after the last run: remove the bullets that the reflections found harmful,
        #    then the bullets past the cap.
        pruned = playbook.pruned(settings.prune_margin)
        kept = pruned.capped(settings.max_bullets)
        notes: dict[str, int | list[dict[str, str]]] = {
            "traces": len(traces),
            "runs": len(runs),
            "read": len(read),
            "skipped": skipped,
            "helpful_tags": counts["helpful_tags"],
            "harmful_tags": counts["harmful_tags"],
            "added": counts["added"],
            "duplicates": counts["duplicates"],
            "refused": counts["refused"],
            "ignored": counts["ignored"],
            "pruned": len(playbook.bullets) - len(pruned.bullets),
            "capped": len(pruned.bullets) - len(kept.bullets),
            "bullets": len(kept.bullets),
        }

        # 5. Render the playbook into its block of rules.md, and keep the text outside the block. This file is
        #    the only part of the tree that the method changes.
        tree = workspace.tree()
        rules = rules_with(tree.files.get(RULES_FILE, ""), kept.text(settings.sections))
        candidate = tree.apply(TreePatch({RULES_FILE: rules or None}))

        # 6. Write the playbook and the tree together, or neither: a tree that fails the adapter's check writes
        #    nothing.
        validation = services.check(candidate)
        if not validation.passed:
            # The playbook stays as the last job left it, so state/ and rules.md still agree.
            workspace.write_output(
                f"kept the last playbook: the new rules fail validation: {validation.message()}", notes
            )
            return
        path.write_text(kept.to_json(), encoding="utf-8")
        workspace.write_tree(candidate)
        workspace.write_output(
            f"traces: {len(read)} of {len(traces)} read, {len(skipped)} skipped; tags: {counts['helpful_tags']} "
            f"helpful, {counts['harmful_tags']} harmful; bullets: {counts['added']} added, "
            f"{len(playbook.bullets) - len(kept.bullets)} removed, {len(kept.bullets)} kept",
            notes,
        )

    def reflect(self, model: ModelBinding, playbook: Playbook, trace: Trace) -> dict[str, Any] | None:
        """The Reflector's analysis of ``trace``: the JSON object of its reply that has a ``key_insight``, and
        whose ``bullet_tags`` is a list when present; ``None`` when the reply has no such object."""
        data = (
            f"Playbook:\n{playbook.text(self.settings.sections) or '(empty)'}\n\n"
            f"Trace:\n{untrusted_text(trace_text(trace), 'recorded trace')}"
        )
        reply = model.chat([{"role": "system", "content": REFLECTOR_PROMPT}, {"role": "user", "content": data}])
        reflection = reply_object(reply, "key_insight")
        if reflection is None or not isinstance(reflection.get("bullet_tags", []), list):
            return None
        return reflection

    def curate(
        self, model: ModelBinding, playbook: Playbook, reflection: Mapping[str, Any], trace: Trace
    ) -> list[object] | None:
        """The Curator's operations for ``reflection``: the ``operations`` list of the JSON object in its reply, or
        ``None`` when the reply has no such object."""
        settings = self.settings
        data = (
            f"Sections: {json.dumps(list(settings.sections), ensure_ascii=False)}\n"
            f"The playbook holds {len(playbook.bullets)} bullets and keeps at most {settings.max_bullets}.\n\n"
            f"Playbook:\n{playbook.text(settings.sections) or '(empty)'}\n\n"
            f"Reflection:\n{untrusted_text(json.dumps(reflection, ensure_ascii=False, indent=2), 'reflection')}\n\n"
            f"Task:\n{untrusted_text(trace.task or '(none)', 'recorded task')}"
        )
        reply = model.chat([{"role": "system", "content": CURATOR_PROMPT}, {"role": "user", "content": data}])
        curation = reply_object(reply, "operations")
        return curation["operations"] if curation is not None and isinstance(curation["operations"], list) else None


def reply_object(reply: str, key: str) -> dict[str, Any] | None:
    """The first JSON object in ``reply`` that has ``key``, with any text or code fence around it; ``None`` when
    the reply has no such object."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(reply):
        if char != "{":
            continue
        try:
            value = decoder.raw_decode(reply, start)[0]
        except ValueError:
            continue
        if isinstance(value, dict) and key in value:
            return value
    return None


__all__ = ["ACE", "ACESettings"]
