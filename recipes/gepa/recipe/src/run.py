#!/usr/bin/env python3
"""One round of the GEPA recipe: go on with the open iteration until it waits for an evaluation.

One iteration of GEPA's search, over two to four rounds:

1. ``plan``: draw a parent from the Pareto fronts of the archive and a minibatch of the train tasks, and evaluate the
   parent on the minibatch. When something else than the last proposal serves, it is a new seed of the search first.
2. ``reflect``: when that evaluation ended, ask the model for a new text of one file of the parent, from the runs and
   their feedback. The child, the parent with this text, runs on the same minibatch.
3. ``compare``: only a child with a higher sum of scores than its parent joins the archive, and then runs on the
   validation tasks. For the first child of a seed, the seed runs on them too.
4. ``validate``: keep the scores, and propose the child when its mean is above that of the harness that serves. The
   recipe has no tests, so the child serves.

Each evaluation outlives the round that starts it, and the next round opens when it ended. The state holds the scores
and the lineage of the candidates, and no text: those are in the artifacts. A round writes the index of the state last,
in one value, and each action before it has a key that follows from the index. So an attempt that runs again repeats
the round from its start and finds what the first one did. A person can activate another harness between two attempts.
So the state holds the plan of an iteration before its first evaluation starts, and the key of an import names its files.
The model's reply is kept before the child is imported.
"""

import hashlib
import json
import time
from collections.abc import Mapping

from archive import Archive
from evaluations import (
    NoScoresError,
    check_model,
    ended_evaluation,
    entry_of,
    evaluated_model,
    places,
    read_examples,
    rollouts_of,
    score_of,
)
from model import Model, ModelRefusedError, ModelUnavailableError, SettingsError
from reef_client import ReefClientError
from reef_client.recipe import Evaluation, Reef
from reflection import extract_new_text, render_prompt

from harness import RULES_FILE, check_components, evolved_paths, with_texts

#: The state keys: the index, the tasks of both benchmarks, and the last reply of the model. ``candidate-<n>`` and
#: ``proposal-<n>`` hold one candidate and the record of one reflection.
INDEX, TASKS, REPLY = "gepa", "tasks", "reply"
#: The most tasks of one evaluation.
MAX_VALIDATION_TASKS = 1000
#: The seconds until the next round when the model did not answer, and the rounds that an iteration waits for it.
MODEL_WAIT_SECONDS = 300.0
MODEL_WAITS = 12
#: The most seconds of one model call. The three attempts of a call (``RETRY_WAITS``) end before Reef stops the round.
MAX_CALL_SECONDS = 900.0

reef = Reef.from_env()
config = reef.config


def setting(name: str, kind: type, default: object) -> object:
    """The config value ``name`` as a ``kind``; ``SettingsError`` for a value that gives none."""
    value = config.get(name, default)
    try:
        return kind(value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"the config value {name} cannot be {value!r}: {exc}") from exc


class Settings:
    """The config of the recipe. ``SettingsError`` for a value that GEPA cannot run with."""

    def __init__(self) -> None:
        self.train_benchmark = str(config.get("train_benchmark") or "")
        self.validation_benchmark = str(config.get("validation_benchmark") or "")
        self.minibatch_size = setting("minibatch_size", int, 3)
        self.validation_rollouts = setting("validation_rollouts", int, 1)
        self.max_metric_calls = setting("max_metric_calls", int, 150)
        self.skip_perfect_score = bool(config.get("skip_perfect_score", True))
        self.perfect_score = setting("perfect_score", float, 1.0)
        self.components = [str(name) for name in setting("components", list, ("rules", "skill"))]
        self.seed = setting("seed", int, 0)
        self.model_timeout_s = setting("model_timeout_s", float, 600.0)
        self.base_rules = str(config.get("base_rules") or "").strip()
        if not self.train_benchmark or not self.validation_benchmark:
            raise SettingsError("set train_benchmark and validation_benchmark to benchmarks that the scenario uses")
        if self.minibatch_size < 1 or self.validation_rollouts < 1 or self.max_metric_calls < 0:
            raise SettingsError(
                "minibatch_size and validation_rollouts must be at least 1, and max_metric_calls at least 0"
            )
        if not 0 < self.model_timeout_s <= MAX_CALL_SECONDS:
            raise SettingsError(f"model_timeout_s is above 0 and at most {MAX_CALL_SECONDS:g}")


class Search:
    """The search as the state holds it, and the settings that it runs with.

    Values: ``archive`` holds the candidates. ``train`` and ``validation`` list ``[task ID, name]`` of the tasks of each
    benchmark, as they were when the run started. ``step`` is the open iteration, or None: its ``phase``, the function
    that goes on with it, and what the phases before it found. ``proposed`` is the last ``{round, artifact, head}``
    that a round proposed, where ``head`` is the harness that the artifact was compared with. ``waited`` holds the
    numbers of the rounds in which the iteration got no answer of the model. ``adds_base_rules`` says whether the harness
    may still get ``base_rules``. ``wait`` is the condition that this round set for the next one in ``ended``, or None;
    the state does not hold it.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.wait: dict | None = None
        index = reef.state.get(INDEX)
        if index is None:
            self.archive = Archive(seed=settings.seed)
            self.step: dict | None = None
            self.proposed: dict | None = None
            self.waited, self.adds_base_rules = [], bool(settings.base_rules)
            reef.state.set(
                TASKS,
                {
                    "train": train_tasks(settings.train_benchmark),
                    "validation": train_tasks(settings.validation_benchmark, MAX_VALIDATION_TASKS),
                },
            )
        else:
            held = index["archive"]
            count = len(held["cursors"])
            self.archive = Archive.from_index(held, [reef.state.get(f"candidate-{n}") for n in range(count)])
            self.step, self.proposed = index["step"], index["proposed"]
            self.waited, self.adds_base_rules = index["waited"], index["adds_base_rules"]
        tasks = reef.state.get(TASKS)
        self.train, self.validation = tasks["train"], tasks["validation"]

    def save(self) -> None:
        """Write the changed candidates, then the index, which makes them count."""
        for number in sorted(self.archive.changed):
            reef.state.set(f"candidate-{number}", self.archive.candidates[number].to_json())
        self.archive.changed.clear()
        index = {
            "archive": self.archive.to_index(),
            "step": self.step,
            "proposed": self.proposed,
            "waited": self.waited,
            "adds_base_rules": self.adds_base_rules,
        }
        reef.state.set(INDEX, index)

    def ended(self, name: str) -> Evaluation | None:
        """The evaluation ``name`` of the step when it finished; None when it still runs, or waits for the scenario's
        model. Then the next round waits for it, and the state is saved. ``NoScoresError`` as ``ended_evaluation``, and
        ``SettingsError`` when its scores come from another model than the earlier ones."""
        entry = self.step["evaluations"][name]
        if name in ("parent", "child"):
            benchmark = self.settings.train_benchmark
            tasks, rollouts, _ = self.minibatch_places()
        else:
            benchmark, rollouts = self.settings.validation_benchmark, self.settings.validation_rollouts
            tasks = [task for task, _ in self.validation]
        found = ended_evaluation(reef, f"i{self.step['iteration']}-{name}", entry, benchmark, tasks, rollouts)
        if isinstance(found, Evaluation):
            entry["model"] = evaluated_model(found)
            step_models = [each["model"] for each in self.step["evaluations"].values()]
            check_model(entry["model"], [*(each.model for each in self.archive.candidates), *step_models])
            return found
        self.save()
        if self.wait is None or "at" not in self.wait:
            # A time stays when another evaluation runs: the one that waits for the model must not wait for that one.
            self.wait = found
            reef.resume_when(**found)
        return None

    def minibatch_places(self) -> tuple[list[str], int, list[tuple[str, int]]]:
        """``places`` of the step's minibatch."""
        return places(self.step["minibatch"], [task for task, _ in self.train])

    def end_step(self, summary: str, **row: object) -> None:
        """End the iteration. ``row`` is the record of its reflection, when it had one."""
        if row:
            reef.state.set(f"proposal-{self.archive.proposals}", {"step": self.archive.steps, **row})
            self.archive.proposals += 1
        notes = {"iteration": self.step["iteration"], "metric_calls": self.archive.metric_calls}
        print(json.dumps({**notes, "summary": summary}, ensure_ascii=False))
        self.step, self.waited = None, []


def train_tasks(benchmark: str, most: int | None = None) -> list[list[str]]:
    """``[ID, name]`` of each task of ``benchmark``, by name. ``SettingsError`` when it has none or more than ``most``,
    or when the scenario does not use each of them for training alone."""
    try:
        tasks = list(reef.tasks(benchmark))
    except ReefClientError as exc:
        if exc.status not in (400, 404):
            raise
        raise SettingsError(f"the scenario does not use the benchmark {benchmark!r}: {exc}") from exc
    held_out = [task["name"] for task in tasks if list(task["splits"]) != ["train"]]
    if held_out:
        raise SettingsError(
            f"the scenario must use each task of {benchmark!r} for training alone, and not {held_out[:5]} so"
        )
    if not tasks or (most is not None and len(tasks) > most):
        raise SettingsError(
            f"the benchmark {benchmark!r} has {len(tasks)} tasks; it needs 1 to {most or 'any number'}"
        )
    return [[task["id"], task["name"]] for task in sorted(tasks, key=lambda task: (task["name"], task["id"]))]


def import_files(name: str, files: Mapping[str, str], parent: str) -> str:
    """The new version ``files``, edited from ``parent``. The same ``name`` with the same files and parent gives the same
    version, and other ones another version."""
    digest = hashlib.sha256(json.dumps([parent, files], sort_keys=True).encode()).hexdigest()[:32]
    return reef.import_artifact(files, key=f"{name}-{digest}", parent_artifact_id=parent)


def plan(search: Search, serving: str) -> bool:
    """Open the next iteration, or end the run when the budget is spent."""
    archive, settings = search.archive, search.settings
    tree = reef.artifact_tree(serving)
    check_components(tree, settings.components)
    if not evolved_paths(tree.files, tree, settings.components):
        if not search.adds_base_rules or "rules" not in settings.components:
            raise SettingsError(
                f"the harness that serves holds no file of {', '.join(settings.components)}, and base_rules gives none that serves"
            )
        files = {**tree.files, RULES_FILE: settings.base_rules}
        artifact = import_files("base-rules", files, serving)
        search.adds_base_rules, search.proposed = False, {
            "round": reef.round.round,
            "artifact": artifact,
            "head": serving,
        }
        search.save()
        return propose(search)
    if archive.served is None or archive.candidates[archive.served].artifact != serving:
        known = [number for number, candidate in enumerate(archive.candidates) if candidate.artifact == serving]
        if known:
            # A proposal serves now, or a person went back to a candidate.
            archive.served = known[-1]
        else:
            # GEPA scores its seed before its first iteration. Here the pass runs with the first child that needs it,
            # at the same price.
            archive.add_seed(serving)
            archive.metric_calls += len(search.validation) * settings.validation_rollouts
    if settings.max_metric_calls and archive.metric_calls >= settings.max_metric_calls:
        search.save()
        served = f"candidate {archive.served} of {len(archive.candidates)} serves"
        reef.finish(f"the budget of {settings.max_metric_calls} metric calls is spent; {served}")
        return False
    iteration = archive.iteration
    parent, minibatch = archive.plan(len(search.train), len(search.validation), settings.minibatch_size)
    artifact = archive.candidates[parent].artifact
    if parent != archive.served:
        # The parent's texts, in the harness that serves now.
        held = reef.artifact_tree(artifact).files
        texts = {path: held[path] for path in evolved_paths(held, tree, settings.components)}
        files = with_texts(tree.files, texts)
        if files != held:
            artifact = import_files(f"parent-{iteration}", files, serving)
    search.step = {
        "phase": "reflect",
        "iteration": iteration,
        "parent": parent,
        "head": serving,
        "minibatch": minibatch,
        "evaluations": {"parent": entry_of(artifact)},
    }
    search.save()
    return True


def reflect(search: Search, serving: str) -> bool:
    """Write the child from the parent's runs on the minibatch."""
    archive, settings, step = search.archive, search.settings, search.step
    evaluation = search.ended("parent")
    if evaluation is None:
        return False
    runs = search.minibatch_places()[2]
    scores = [score_of(rollout) for rollout in rollouts_of(evaluation, runs)]
    if settings.skip_perfect_score and all(score >= settings.perfect_score for score in scores):
        archive.metric_calls += len(scores)
        search.end_step("the parent scored perfectly on the minibatch")
        return True
    head = reef.artifact_tree(step["head"])
    files = reef.artifact_tree(step["evaluations"]["parent"]["artifact"]).files
    paths = evolved_paths(files, head, settings.components)
    component = archive.component(step["parent"], paths)
    try:
        reply = reflection(search, evaluation, runs, files[component])
    except ModelUnavailableError as exc:
        # An attempt that runs again does not count its round twice.
        if reef.round.round not in search.waited:
            search.waited.append(reef.round.round)
        if len(search.waited) < MODEL_WAITS:
            search.save()
            print(f"{exc}; the next round asks again")
            reef.resume_when(at=time.time() + MODEL_WAIT_SECONDS)
            return False
        reply, problem = "", f"no answer in {MODEL_WAITS} rounds: {exc}"
    except ModelRefusedError as exc:
        reply, problem = "", str(exc)
    else:
        problem = "the reply holds no new text"
    archive.metric_calls += len(scores)
    archive.pass_component(step["parent"], paths)
    row = {
        "parent": step["parent"],
        "served": archive.served,
        "component": component,
        "parent_scores": scores,
        "child_scores": None,
        "accepted": False,
        "candidate": None,
    }
    text = extract_new_text(reply)
    if not text:
        search.end_step(f"no child of candidate {step['parent']}: {problem}", **row)
        return True
    child_files, child = {**files, component: text}, step["head"]
    if child_files != head.files:
        try:
            child = import_files(f"child-{step['iteration']}", child_files, child)
        except ReefClientError as exc:
            if exc.status not in (400, 413):
                raise
            search.end_step("Reef refused the child", **row, problems=[str(exc)[:2000]])
            return True
    step.update(phase="compare", row=row)
    step["evaluations"]["child"] = entry_of(child)
    return True


def reflection(search: Search, evaluation: Evaluation, runs: list[tuple[str, int]], text: str) -> str:
    """The model's reply about ``text``, the parent's file, from its ``runs``. The state keeps it for an attempt that
    runs again, before anything follows from it."""
    kept = reef.state.get(REPLY)
    if kept is None or kept["iteration"] != search.step["iteration"]:
        prompt = render_prompt(text, read_examples(reef, evaluation, runs, dict(search.train)))
        reply = Model.of_config(reef, config, search.settings.model_timeout_s).chat(prompt)
        kept = {"iteration": search.step["iteration"], "text": reply}
        reef.state.set(REPLY, kept)
    return kept["text"]


def compare(search: Search, serving: str) -> bool:
    """Accept the child when it beats its parent on the minibatch. A failed run of the child counts as 0, or as the
    score of the parent when that is lower, so it never helps the child (``Archive.scored_runs``)."""
    archive, step = search.archive, search.step
    row, child = step["row"], step["evaluations"]["child"]["artifact"]
    scored: list[float | None] = [None] * len(step["minibatch"])
    try:
        evaluation = search.ended("child")
    except NoScoresError as exc:
        print(exc)
    else:
        if evaluation is None:
            return False
        scored = [rollout["score"] for rollout in rollouts_of(evaluation, search.minibatch_places()[2])]
    pairs = zip(scored, row["parent_scores"], strict=True)
    scores = [min(0.0, parent) if score is None else float(score) for score, parent in pairs]
    archive.metric_calls += len(scores)
    row["child_scores"] = scores
    summary = f"the child scored {sum(scores):g} on the minibatch and its parent {sum(row['parent_scores']):g}"
    if sum(scores) <= sum(row["parent_scores"]):
        archive.reject()
        search.end_step(summary, **row)
        return True
    if child == step["head"]:
        search.end_step("the child is the harness that serves", **row)
        return True
    candidate = archive.add_child(child, step["parent"], scores)
    step.update(phase="validate", row={**row, "accepted": True, "candidate": candidate}, candidate=candidate)
    step["served"] = archive.served
    step["evaluations"]["validation"] = entry_of(child)
    if not archive.is_validated(archive.served):
        step["evaluations"]["seed-validation"] = entry_of(step["head"])
        if archive.candidates[archive.served].runs is not None:
            # A pass without a score runs again, for its price. That of a seed's first pass is counted since ``plan``.
            archive.metric_calls += len(search.validation) * search.settings.validation_rollouts
            # Before the scores: an attempt that finds them must also find their price.
            search.save()
    print(f"{summary}, so candidate {candidate} goes to validation")
    return True


def validate(search: Search, serving: str) -> bool:
    """Keep the validation scores, and propose the child when its mean is above that of the harness that serves. A
    child whose every run failed scores 0 on each task, and is not proposed."""
    archive, settings, step = search.archive, search.settings, search.step
    order = [task for task, _ in search.validation]
    waits = False
    for name, number in (("validation", step["candidate"]), ("seed-validation", step["served"])):
        if name not in step["evaluations"] or archive.is_validated(number):
            continue
        runs: list[list[float | None]] = [[None] * settings.validation_rollouts for _ in order]
        model = None
        try:
            evaluation = search.ended(name)
        except NoScoresError:
            if name == "seed-validation":
                raise
        else:
            if evaluation is None:
                waits = True
                continue
            tasks = {task["task"]: task["rollouts"] for task in evaluation.tasks}
            runs = [[rollout["score"] for rollout in tasks[task]] for task in order]
            model = step["evaluations"][name]["model"]
        archive.record_validation(number, runs, model)
    if waits:
        # Both evaluations run at once. ``ended`` saved the state before the scores that came after it: save again.
        search.save()
        return False
    archive.metric_calls += len(order) * settings.validation_rollouts
    means = paired_means(archive.scored_runs(step["candidate"]), archive.candidates[step["served"]].runs)
    summary = "no validation run has a score of the harness that serves"
    better = False
    if means is not None:
        better = means[0] - means[1] > 0
        summary = f"candidate {step['candidate']} scored {means[0]:.4f} on validation, against {means[1]:.4f}"
    head = step["head"]
    search.end_step(summary, **step["row"])
    if better and serving == head:
        artifact = archive.candidates[step["candidate"]].artifact
        search.proposed = {"round": reef.round.round, "artifact": artifact, "head": head}
        search.save()
        return propose(search)
    return True


def paired_means(child: list, served: list) -> tuple[float, float] | None:
    """The mean scores of both versions over the rollouts that have a score of the harness that serves, None when there
    is none. ``child`` has a score for each rollout (``Archive.scored_runs``)."""
    pairs = [pair for mine, theirs in zip(child, served, strict=True) for pair in zip(mine, theirs, strict=True)]
    scored = [(mine, theirs) for mine, theirs in pairs if theirs is not None]
    if not scored:
        return None
    return sum(mine for mine, _ in scored) / len(scored), sum(theirs for _, theirs in scored) / len(scored)


def propose(search: Search) -> bool:
    """Propose the version of ``search.proposed`` and end the round, so that it serves. When a person must review its
    change, it stays in the artifact list, and the search goes on from the harness that serves."""
    try:
        reef.propose(search.proposed["artifact"])
    except ReefClientError as exc:
        if exc.status != 400:
            raise
        print(f"the new version does not serve: {exc}")
        search.proposed = None
        return True
    return False


PHASES = {"reflect": reflect, "compare": compare, "validate": validate}


def main() -> None:
    settings = Settings()
    serving = reef.round.serving_artifact
    if serving is None:
        raise SettingsError("the scenario serves no harness")
    Model.of_config(reef, config, settings.model_timeout_s)
    search = Search(settings)
    if search.proposed is not None and not search.archive.candidates:
        # The version only gave the harness its base rules. When it does not serve, the one that serves may need them.
        search.adds_base_rules = serving != search.proposed["artifact"]
    if search.proposed is not None and search.proposed["round"] == reef.round.round:
        # An attempt that runs again after it wrote the state proposes the same version again, unless a person activated
        # another harness since: the version was not compared with that one.
        if search.proposed["head"] != serving:
            print("the new version is not proposed: another harness serves than the one that it was compared with")
            search.proposed = None
        elif not propose(search):
            return
    goes_on = True
    while goes_on:
        goes_on = plan(search, serving) if search.step is None else PHASES[search.step["phase"]](search, serving)


if __name__ == "__main__":
    try:
        main()
    except (SettingsError, NoScoresError) as exc:
        # A person must correct the config or the deployment: no attempt can pass, so the run ends with the reason.
        reef.finish(str(exc)[:1000])
