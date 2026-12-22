#!/usr/bin/env python3
"""One round of the Meta-Harness recipe: go on with the search until it waits for an evaluation.

One iteration of the search, over two or three rounds:

1. ``propose_tree``: show the proposer the whole search so far and ask it once for one complete tree. The reply names the
   tree that it branches from. A refused reply (invalid, or a tree that the search holds) ends the iteration here, and
   the next prompt says why. Else Reef stores the tree and runs it on the benchmark. The harness that serves runs too,
   when it has no scores yet.
2. ``compare_trees``: when the evaluations ended, keep the scores, and propose the tree when its mean is above that of the
   harness that serves. The recipe has no tests, so the tree serves. Without a better tree, the round goes on with the
   next iteration.

Each evaluation outlives the round that starts it, and the next round opens when it ended. The state holds the scores,
the lineage and what the proposer said. The files are in the artifacts, and the texts of the runs in the evaluations. A
round writes the index of the state last, in one value, and each action before it has a key that follows from the index.
So an attempt that runs again repeats the round from its start and finds what the first one did. The proposer's reply is
kept before anything follows from it, with the harness that served then: a person can activate another one between two
attempts, and each key still names the same tree.
"""

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from evaluations import NoScoresError, ended_evaluation, evaluated_model, new_entry, same_model
from models import Model, ModelUnavailableError, NoReplyError, SettingsError
from population import SYSTEM_PROMPT, Member, clipped, member_json, paired_means, proposal_prompt, run_excerpts
from proposal import check_files, checksum, parse_proposal
from reef_client import ReefClientError
from reef_client.recipe import ArtifactTree, Reef

#: ``full_history`` branches from any tree; ``incumbent_only``, the greedy control, from the one that serves.
MODES = ("full_history", "incumbent_only")
#: The state keys: the index, the tasks with their instructions, and the last reply of the proposer. ``member-<n>`` holds
#: one tree of the search.
INDEX, TASKS, REPLY = "search", "tasks", "reply"
#: How many of the latest refused replies a prompt shows.
RECENT_ATTEMPTS = 5
#: The seconds after which a round starts no other proposal, and the most seconds of one. Both together leave time to
#: store the tree: Reef stops a script at ``src.timeout_sec`` and counts the attempt as failed.
ROUND_SECONDS = 3600.0
MAX_MODEL_SECONDS = 3000.0
#: The seconds until the next round when the proposer does not answer, and the rounds in a row without an answer after
#: which the iteration ends.
RETRY_SECONDS = 300.0
MAX_WAITS = 12
#: The most tasks of one evaluation, and the most rollouts of one tree.
MAX_TASKS = 1000
MAX_RUNS_OF_TREE = 10_000
#: The most rollouts of one task that Reef runs in one evaluation.
MAX_ROLLOUTS_PER_TASK = 64
#: The most bytes of a state value as JSON, below the 1 MiB that Reef takes, and the most characters of each text of the
#: proposer or of an error that the state keeps beside other values.
MAX_STATE_BYTES = 900_000
MAX_NOTE_CHARACTERS = 4000

started = time.monotonic()
reef = Reef.from_env()


class Settings:
    """The config of the recipe. ``SettingsError`` for a value that the search cannot run with."""

    def __init__(self, config: dict[str, Any]) -> None:
        try:
            self.benchmark = str(config.get("benchmark") or "")
            self.rollouts_per_task = int(config.get("rollouts_per_task", 1))
            self.iterations = int(config.get("iterations", 4))
            self.max_files = int(config.get("max_files", 32))
            self.max_runs = int(config.get("max_runs", 16))
            self.run_chars = int(config.get("run_chars", 4000))
            model_seconds = float(config.get("model_timeout_s", 1800))
        except (TypeError, ValueError) as exc:
            raise SettingsError(f"a limit of the config is no number: {exc}") from exc
        self.mode = str(config.get("mode") or MODES[0])
        self.components = config.get("components") or []
        self.instruction = str(config.get("instruction") or "")
        if not self.benchmark:
            raise SettingsError("set benchmark to a benchmark that the scenario uses for training")
        if self.mode not in MODES:
            raise SettingsError(f"mode must be one of {', '.join(MODES)}")
        if not isinstance(self.components, list) or not all(isinstance(name, str) for name in self.components):
            raise SettingsError("components lists parts of the harness")
        if len(set(self.components)) != len(self.components):
            raise SettingsError("components must not repeat a part")
        for name, value, least in (
            ("rollouts_per_task", self.rollouts_per_task, 1),
            ("iterations", self.iterations, 0),
            ("max_files", self.max_files, 1),
            ("max_runs", self.max_runs, 0),
            ("run_chars", self.run_chars, 1),
        ):
            if value < least:
                raise SettingsError(f"{name} must be at least {least}")
        if self.rollouts_per_task > MAX_ROLLOUTS_PER_TASK:
            raise SettingsError(f"rollouts_per_task must be at most {MAX_ROLLOUTS_PER_TASK}")
        if not 0 < model_seconds <= MAX_MODEL_SECONDS:
            raise SettingsError(f"model_timeout_s is above 0 and at most {MAX_MODEL_SECONDS:g}")
        self.model = Model.of_config(config, model_seconds)

    def parts(self, tree: ArtifactTree) -> list[str]:
        """The parts of the adapter's tree that a proposal may change."""
        unsupported = [name for name in self.components if name not in tree.parts]
        if unsupported:
            raise SettingsError(
                f"components names {', '.join(unsupported)}, not a part of the {tree.adapter} harness: "
                f"{', '.join(tree.parts)}"
            )
        return self.components or list(tree.parts)


class Search:
    """The search as the state holds it.

    Values: ``members`` holds the trees, in the order in which the search first saw them. ``tasks`` lists ``[item ID,
    instruction]`` of each task, as they were when the run started. ``iteration`` is the number of the last iteration
    that has a proposal or a refused reply, from 1; 0 before the first. ``step`` is the comparison that is open, or None:
    the numbers of its ``candidate`` and its ``head`` in ``members``, the artifact ``serving`` that served, and the
    entries ``evaluations`` (``evaluations``). ``attempts`` holds the latest refused replies. ``proposed`` is the last
    ``{round, artifact, head}`` that a round proposed, where ``head`` is the artifact that served and that the tree was
    compared with, and ``first_wait`` the first of the rounds in a row that got no answer of the proposer, or None.
    ``scored_model`` is the model that every score of the state comes from (``same_model``), or None before the first
    one. ``new`` holds the keys of the evaluations that ended in this round. ``changed`` holds the numbers of the
    members that the state does not hold yet.
    """

    def __init__(self, settings: Settings) -> None:
        index = reef.state.get(INDEX)
        if index is None:
            reef.state.set(TASKS, benchmark_tasks(settings))
            index = {
                "members": 0,
                "iteration": 0,
                "step": None,
                "attempts": [],
                "proposed": None,
                "first_wait": None,
                "scored_model": None,
            }
        self.tasks: list[list[str]] = reef.state.get(TASKS)
        self.members = [Member(**reef.state.get(f"member-{number}")) for number in range(index["members"])]
        self.iteration: int = index["iteration"]
        self.step: dict[str, Any] | None = index["step"]
        self.attempts: list[dict[str, Any]] = index["attempts"]
        self.proposed: dict[str, Any] | None = index["proposed"]
        self.first_wait: int | None = index["first_wait"]
        self.scored_model: dict[str, Any] | None = index["scored_model"]
        self.new: set[str] = set()
        self.changed: set[int] = set()

    def save(self) -> None:
        """Write the changed members, then the index, which makes them count."""
        for number in sorted(self.changed):
            reef.state.set(f"member-{number}", self.members[number].to_json())
        self.changed.clear()
        index = {
            "members": len(self.members),
            "iteration": self.iteration,
            "step": self.step,
            "attempts": self.attempts,
            "proposed": self.proposed,
            "first_wait": self.first_wait,
            "scored_model": self.scored_model,
        }
        reef.state.set(INDEX, index)

    def add(self, member: Member) -> int:
        """Add ``member`` and return its number."""
        self.members.append(member)
        self.changed.add(len(self.members) - 1)
        return len(self.members) - 1

    def number_of(self, tree: str) -> int | None:
        """The number of the member whose checksum is ``tree``, or None."""
        return next((number for number, member in enumerate(self.members) if member.tree == tree), None)

    def head(self, tree: ArtifactTree) -> int:
        """The number of the member that serves, whose files are ``tree``: a new one when something else than a tree of
        the search serves."""
        number = self.number_of(checksum(tree.files))
        if number is not None:
            return number
        origin = "release" if self.members else "seed"
        return self.add(Member(checksum(tree.files), tree.artifact_id, origin))

    def refuse(self, problem: str) -> None:
        """End the iteration without a tree. The next prompts show ``problem``."""
        print(json.dumps({"iteration": self.iteration, "refused": problem}))
        attempt = {"step": self.iteration, "status": "refused", "error": clipped(problem, MAX_NOTE_CHARACTERS)}
        self.attempts = [*self.attempts, attempt][-RECENT_ATTEMPTS:]
        self.save()


def benchmark_tasks(settings: Settings) -> list[list[str]]:
    """``[item ID, instruction]`` of each task of the benchmark, by name. ``SettingsError`` for a benchmark that the
    search cannot run on. Long instructions are clipped, so that the state holds them all."""
    try:
        tasks = list(reef.tasks(settings.benchmark))
    except ReefClientError as exc:
        if exc.status not in (400, 404):
            raise
        raise SettingsError(f"the scenario does not use the benchmark {settings.benchmark!r}: {exc.body}") from exc
    held_out = [task["name"] for task in tasks if list(task["splits"]) != ["train"]]
    if held_out:
        raise SettingsError(
            f"the scenario must use each task of {settings.benchmark!r} for training alone, and not {held_out[:5]} so"
        )
    runs = len(tasks) * settings.rollouts_per_task
    if not 1 <= len(tasks) <= MAX_TASKS or runs > MAX_RUNS_OF_TREE:
        raise SettingsError(
            f"the benchmark {settings.benchmark!r} has {len(tasks)} tasks and one tree would run {runs} rollouts: the "
            f"limits are 1 to {MAX_TASKS} tasks and {MAX_RUNS_OF_TREE} rollouts"
        )
    rows = []
    for task in sorted(tasks, key=lambda task: (task["name"], task["id"])):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(reef.download_task(task["id"], directory)) / "instruction.md"
            rows.append([task["id"], path.read_text(encoding="utf-8") if path.is_file() else ""])
    limit = MAX_STATE_BYTES
    kept = rows
    while len(json.dumps(kept)) > MAX_STATE_BYTES and limit:
        limit //= 2
        kept = [[task_id, clipped(instruction, limit)] for task_id, instruction in rows]
    return kept


def shown_members(search: Search, settings: Settings, head: Member) -> list[Member]:
    """The trees that a proposal may branch from. ``full_history`` takes the seed, every proposal and ``head``, and
    ``incumbent_only`` takes ``head`` alone. Another harness that a person activated is one only while it serves."""
    return [
        member
        for member in search.members
        if member is head or (settings.mode == "full_history" and member.origin != "release")
    ]


def ask(search: Search, settings: Settings, tree: ArtifactTree) -> dict[str, Any] | None:
    """The proposer's reply of the next iteration: ``{iteration, head, serving, text, problem}``, with ``problem`` when
    there is no text to read; None when the next round must ask again. ``head`` is the number of the member that served
    at the call. The state keeps the reply, so an attempt that runs again asks no model twice."""
    iteration = search.iteration + 1
    kept = reef.state.get(REPLY)
    if kept is not None and kept["iteration"] == iteration:
        return kept
    head = search.head(tree)
    # The member that serves must be in the state before a reply names it.
    search.save()
    serves = search.members[head]
    members = shown_members(search, settings, serves)
    state = {
        "mode": settings.mode,
        "adapter": tree.adapter,
        "config_targets": list(tree.config_targets),
        "parts": tree.parts,
        "evolvable_parts": settings.parts(tree),
        "max_files": settings.max_files,
        "served_candidate_id": serves.tree,
        "evaluation_tasks": {f"t{number}": text for number, (_, text) in enumerate(search.tasks, start=1)},
        "population": [
            member_json(member, reef.artifact_tree(member.artifact).files, member is serves) for member in members
        ],
        "runs": run_excerpts(
            reef, members, serves, search.new, max_runs=settings.max_runs, run_chars=settings.run_chars
        ),
        "attempts": search.attempts,
    }
    if settings.instruction:
        state["instruction"] = settings.instruction
    text, problem = "", None
    try:
        text = settings.model.chat(SYSTEM_PROMPT, proposal_prompt(state))
    except NoReplyError as exc:
        problem = str(exc)
    except ModelUnavailableError as exc:
        # The number of the round counts, so an attempt that runs again does not count its round twice.
        if search.first_wait is None:
            search.first_wait = reef.round.round
        if reef.round.round - search.first_wait + 1 < MAX_WAITS:
            search.save()
            print(f"{exc}: the next round asks again in {RETRY_SECONDS:g} s")
            reef.resume_when(at=time.time() + RETRY_SECONDS)
            return None
        problem = f"no answer in {MAX_WAITS} rounds: {exc}"
    if len(json.dumps(text)) > MAX_STATE_BYTES:
        text, problem = "", f"the reply holds more than {MAX_STATE_BYTES} bytes as JSON"
    kept = {"iteration": iteration, "head": head, "serving": tree.artifact_id, "text": text, "problem": problem}
    reef.state.set(REPLY, kept)
    return kept


def propose_tree(search: Search, settings: Settings) -> bool:
    """Run the next iteration up to its evaluations, or end the run after the last one. Answers whether the round goes
    on."""
    if settings.iterations and search.iteration >= settings.iterations:
        search.save()
        head = next((member for member in search.members if member.artifact == reef.round.serving_artifact), None)
        served = "the harness that serves" if head is None else f"the harness {head.tree}, which serves,"
        score = None if head is None else head.mean_score()
        reef.finish(
            f"{search.iteration} iterations are done, and {served} has "
            + ("no score" if score is None else f"the mean score {score:.4f}")
        )
        return False
    if time.monotonic() - started > ROUND_SECONDS:
        search.save()
        print(f"{search.iteration} iterations are done: the next round goes on")
        reef.resume_when(at=time.time())
        return False
    tree = reef.artifact_tree(str(reef.round.serving_artifact))
    parts = settings.parts(tree)
    reply = ask(search, settings, tree)
    if reply is None:
        return False
    search.iteration, search.first_wait = reply["iteration"], None
    members = shown_members(search, settings, search.members[reply["head"]])
    try:
        if reply["problem"] is not None:
            raise ValueError(reply["problem"])
        proposal = parse_proposal(reply["text"])
        parent = next((member for member in members if member.tree == proposal["parent_id"]), None)
        if parent is None:
            raise ValueError(f"parent_id must name a candidate of the population ({settings.mode} mode)")
        files = proposal["files"]
        check_files(files, reef.artifact_tree(parent.artifact).files, tree.parts, parts, settings.max_files)
        candidate = Member(
            checksum(files),
            "",
            "method",
            parent=parent.tree,
            hypothesis=clipped(proposal["hypothesis"], MAX_NOTE_CHARACTERS),
            changes=clipped(proposal["changes"], MAX_NOTE_CHARACTERS),
        )
        if search.number_of(candidate.tree) is not None:
            raise ValueError(f"the tree repeats candidate {candidate.tree}")
        try:
            candidate.artifact = reef.import_artifact(
                files, key=f"candidate-{search.iteration}", parent_artifact_id=parent.artifact
            )
        except ReefClientError as exc:
            if exc.status not in (400, 413):
                raise
            raise ValueError(exc.body) from exc
    except ValueError as exc:
        search.refuse(str(exc))
        return True
    search.step = {
        "candidate": search.add(candidate),
        "head": reply["head"],
        "serving": reply["serving"],
        "evaluations": {"head": new_entry(), "candidate": new_entry()},
    }
    return True


def compare_trees(search: Search, settings: Settings) -> bool:
    """Keep the scores of the proposed tree, and propose it when its mean is above that of the harness that served when
    the iteration began. Answers whether the round goes on. ``SettingsError`` when they come from another model than the
    earlier scores."""
    step = search.step
    waiting = None
    for name in ("head", "candidate"):
        member = search.members[step[name]]
        if member.runs is not None:
            continue
        try:
            found = ended_evaluation(
                reef,
                f"i{search.iteration}-{name}",
                step["evaluations"][name],
                member.artifact,
                settings.benchmark,
                [task_id for task_id, _ in search.tasks],
                settings.rollouts_per_task,
            )
        except NoScoresError as exc:
            if name == "head":
                raise SettingsError(f"the harness that serves cannot be scored: {exc}") from exc
            print(exc)
            member.runs = [[None] * settings.rollouts_per_task for _ in search.tasks]
        else:
            if isinstance(found, dict):
                if waiting is None or "at" not in waiting:
                    # A time stays when the other evaluation runs: the one that waits for the model must not wait for it.
                    waiting = found
                continue
            # Saved with the scores, so an attempt that runs again finds the same model with them.
            search.scored_model = same_model(search.scored_model, evaluated_model(reef, found.key))
            scores = {task["task"]: [rollout["score"] for rollout in task["rollouts"]] for task in found.tasks}
            member.runs = [
                [None if score is None else float(score) for score in scores[task_id]] for task_id, _ in search.tasks
            ]
            member.evaluation = found.key
            search.new.add(found.key)
        search.changed.add(step[name])
    if waiting is not None:
        # Both evaluations run at once; the next round opens for the last one that is not done, or at the time of one that
        # waits for the model.
        search.save()
        reef.resume_when(**waiting)
        return False
    candidate, head = search.members[step["candidate"]], search.members[step["head"]]
    means = paired_means(candidate, head)
    # The difference of the means decides, as in Reef's compare policy.
    candidate.selected = means is not None and means[0] - means[1] > 0
    search.changed.add(step["candidate"])
    summary: dict[str, Any] = {
        "iteration": search.iteration,
        "candidate": candidate.tree,
        "selected": candidate.selected,
    }
    if means is not None:
        summary.update(candidate_mean=means[0], current_mean=means[1])
    print(json.dumps(summary))
    search.step = None
    if candidate.selected and reef.round.serving_artifact == step["serving"]:
        search.proposed = {"round": reef.round.round, "artifact": candidate.artifact, "head": step["serving"]}
        search.save()
        return propose(search)
    return True


def propose(search: Search) -> bool:
    """Propose the tree of ``search.proposed`` and end the round, so that it serves. When a person must review its
    change, it stays in the artifact list, and the search goes on from the harness that serves."""
    try:
        reef.propose(search.proposed["artifact"])
    except ReefClientError as exc:
        if exc.status != 400:
            raise
        print(f"the new tree does not serve: {exc.body}")
        search.proposed = None
        return True
    return False


def main() -> None:
    settings = Settings(reef.config)
    if reef.round.serving_artifact is None:
        raise SettingsError("the scenario serves no harness")
    search = Search(settings)
    if search.proposed is not None and search.proposed["round"] == reef.round.round:
        # An attempt that runs again after it wrote the state proposes the same tree again, unless a person activated
        # another harness since: the tree was not compared with that one.
        if search.proposed["head"] != reef.round.serving_artifact:
            print("the new tree is not proposed: another harness serves than the one that it was compared with")
            search.proposed = None
        elif not propose(search):
            return
    goes_on = True
    while goes_on:
        goes_on = propose_tree(search, settings) if search.step is None else compare_trees(search, settings)


if __name__ == "__main__":
    try:
        main()
    except SettingsError as exc:
        # A person must correct the config or the deployment: no attempt can pass, so the run ends with the reason.
        reef.finish(str(exc)[:1000])
