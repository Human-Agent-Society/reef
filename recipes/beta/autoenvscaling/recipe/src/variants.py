"""The variants: tasks that the Designer writes from a parent, harder or simpler than it, each in one slot of a batch."""

import hashlib
import json
import tempfile
import time
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from admission import AdmissionError, content_of, digest_of, files_of, task_files, task_toml
from calibration import CalibrationRule
from claude import TOTAL_SECONDS, Designer, NoAnswerError, OutageError, RunRefusedError
from contamination import ReferenceTasks
from reef_client import ReefClientError
from reef_client.recipe import Reef

PROMPTS = Path(__file__).parent / "prompts"
PROMPT = (
    "Write a {direction} variant of the task in ../inputs/parent/ as one Harbor task in ./task/, following your "
    "rules. Start with ../inputs/variant.md."
)
REASONS = {
    "harder": "the solver passes the parent too often to learn from it.",
    "simpler": "the solver passes the parent too rarely to learn from it.",
}
TOKEN_REFUSAL = (
    "the check refused the task: a file in ./task/ holds this run's credential. Remove it from the task; a task "
    "that holds it is never checked or admitted."
)
#: What the log says of a task that holds the token, whether the agent asks for a check of it or finished it.
TOKEN_WARNING = "its task holds the token of Claude Code, which may have left the sandbox: make a new token"
#: The seconds between two looks at a run: the first after a change, and the most.
FIRST_PAUSE = 60
LONGEST_PAUSE = 300
#: The checks of a finished variant that may give no score, and the seconds between two.
CHECK_ATTEMPTS = 3
OUTAGE_SECONDS = 300
#: The seconds after which a run that did not end counts as lost: a little more than a run can take.
LOST_SECONDS = TOTAL_SECONDS + 1800
#: The looks at a model that does not serve its new version yet, before the variant counts as not measured.
MODEL_WAITS = 24
#: The most characters of an error that the agent reads, and of the reason of an end in the log.
ERROR_CHARACTERS = 3000
REASON_CHARACTERS = 500


def new_slot(number: int, parent: Mapping[str, Any]) -> dict[str, Any]:
    """The slot ``number`` of the run of the recipe, for a variant of ``parent``, as the state keeps it.

    ``stage`` is ``waits``, ``runs`` while the Designer writes, ``last`` while the finished task is checked,
    ``calibrates`` while the policy runs it, and ``ended``, with ``result`` (``variant``, ``variant_refused``,
    ``variant_outage`` or ``variant_held_token``), ``reason``, which the state does not keep, and ``task`` and
    ``benchmark``, the item ID of an accepted variant and its benchmark, else None. ``is_open`` says that its sandbox may
    run. ``after`` is the time of the next look, and ``until`` the one after which the run counts as lost. ``answered``
    counts the checks that the agent got an answer for, and ``used`` those that ran. ``candidate`` is the task in check:
    ``{digest, benchmark, task, evaluation, agent, attempt, oracle}``. ``passed`` is the last one that passed:
    ``{digest, task, benchmark}``. ``calibration`` is None before the first rollout of the policy
    (``CalibrationRule.new``)."""
    return {
        "number": number,
        "parent": dict(parent),
        "stage": "waits",
        "is_open": False,
        "after": 0.0,
        "pause": FIRST_PAUSE,
        "until": 0.0,
        "answered": 0,
        "used": 0,
        "evaluations": 0,
        "candidate": None,
        "passed": None,
        "calibration": None,
        "result": None,
        "reason": "",
        "task": None,
        "benchmark": None,
    }


class TokenHeldError(AdmissionError):
    """The task holds the token of Claude Code."""


@contextmanager
def reading_agent_text() -> Iterator[None]:
    """Refuses the variant for each error of its block, which reads what an agent wrote and calls nothing outside. An
    error that no code expects would end the round, and each further attempt would meet it again."""
    try:
        yield
    except AdmissionError:
        raise
    except Exception as exc:
        raise AdmissionError(f"the task cannot be read: {type(exc).__name__}: {exc}") from None


class Variants:
    """Takes the slots of a batch through their stages.

    Values: ``run`` is a name that no other run of a recipe has. ``max_checks``, at least 1, is the checks of one run.
    ``references`` is None without a contamination check, which refuses a variant when ``is_refusing``. ``calibration``
    is None without one.
    ``step`` does what a slot can do now, and changes the slot. It can run again on the slot as the state had it: the
    names of its sandbox, its tasks and its evaluations follow from the slot and from the files of the task.
    """

    def __init__(
        self,
        reef: Reef,
        designer: Designer,
        run: str,
        *,
        max_checks: int,
        references: ReferenceTasks | None,
        is_refusing: bool,
        calibration: CalibrationRule | None,
    ) -> None:
        self.reef = reef
        self.designer = designer
        self.run = run
        self.max_checks = max_checks
        self.references = references
        self.is_refusing = is_refusing
        self.calibration = calibration
        self.parents: dict[str, tuple[str, dict[str, bytes]]] = {}

    def name(self, slot: Mapping[str, Any]) -> str:
        return f"{self.run}-variant-{slot['number']}"

    def parent(self, slot: Mapping[str, Any]) -> tuple[str, dict[str, bytes]]:
        """The name and the files of the slot's parent. ``AdmissionError`` when the scenario uses it no more."""
        task = slot["parent"]["task"]
        if task not in self.parents:
            with tempfile.TemporaryDirectory(prefix="autoenvscaling-") as directory:
                try:
                    found = self.reef.download_task(task, directory)
                except ReefClientError as exc:
                    if exc.status != 404:
                        raise
                    raise AdmissionError("the scenario uses its parent no more") from None
                self.parents[task] = (found.name, files_of(found))
        return self.parents[task]

    def step(self, slot: dict[str, Any], *, may_calibrate: bool) -> None:
        """Do what ``slot`` can do now. Without ``may_calibrate``, no calibration starts."""
        try:
            if slot["stage"] == "waits":
                self.start(slot)
            elif slot["stage"] == "runs" and slot["after"] <= time.time():
                self.look(slot)
            elif slot["stage"] == "last" and slot["after"] <= time.time():
                self.check_last(slot)
            # Also right after the checks passed.
            if slot["stage"] == "calibrates" and slot["after"] <= time.time():
                if slot["calibration"] is None and not may_calibrate:
                    self.wait(slot, is_change=True)
                else:
                    self.calibrate(slot)
        except OutageError as exc:
            self.end(slot, "variant_outage", str(exc))
        except TokenHeldError:
            self.end(slot, "variant_held_token", TOKEN_WARNING)
        except (AdmissionError, RunRefusedError) as exc:
            self.end(slot, "variant_refused", str(exc))
        except NoAnswerError as exc:
            print(f"no look at {self.name(slot)}: {exc}")
            self.wait(slot, is_change=False)
        if slot["stage"] == "runs" and time.time() >= slot["until"]:
            # Whatever E2B says: a run whose own clock died never ends.
            self.end(slot, "variant_outage", "the run did not end in its time")

    def end(self, slot: dict[str, Any], result: str, reason: str = "") -> None:
        reason = self.designer.redacted(reason)[:REASON_CHARACTERS]
        slot.update(stage="ended", result=result, reason=reason, candidate=None, passed=None, calibration=None)

    def pass_checks(self, slot: dict[str, Any]) -> None:
        """Take the task that passed last on to its calibration, or accept it without one."""
        if self.calibration is None:
            self.accept(slot)
        else:
            slot.update(stage="calibrates", candidate=None, after=time.time(), pause=FIRST_PAUSE)

    def calibrate(self, slot: dict[str, Any]) -> None:
        """Run the task with the policy that serves, as far as it goes now, and accept or refuse it. A calibration that
        only measures accepts it also when nothing could be measured."""
        try:
            if not self.measure(slot):
                return
        except AdmissionError as exc:
            if self.calibration.is_refusing:
                raise
            print(self.designer.redacted(f"{self.name(slot)} trains, and its calibration found: {exc}"))
        self.accept(slot)

    def measure(self, slot: dict[str, Any]) -> bool:
        """Whether the rollouts of the policy have ended. ``AdmissionError`` when they did not show that the variant fits
        the policy."""
        serving = self.reef.round.serving_artifact
        if slot["calibration"] is None or slot["calibration"]["artifact"] != serving:
            self.start_calibration(slot, serving)
        calibration, passed = slot["calibration"], slot["passed"]
        # The key names the version too: another one can serve before an attempt after a stop.
        version = hashlib.sha256(str(serving).encode()).hexdigest()[:12]
        while True:
            key = f"variant-{slot['number']}-calibration-{slot['evaluations']}-{version}-{calibration['number']}"
            try:
                evaluation = self.reef.evaluate(
                    key=key,
                    harness="terminus-2",
                    harness_kwargs=self.calibration.agent,
                    model="active",
                    benchmark=passed["benchmark"],
                    task_names=[passed["task"]],
                    rollouts_per_task=calibration["count"],
                )
            except ReefClientError as exc:
                if is_model_not_ready(exc) and calibration["waits"] < MODEL_WAITS:
                    calibration["waits"] += 1
                    print(f"{self.name(slot)} waits for the model: {exc}")
                    self.wait_for_calibration(slot)
                    return False
                if exc.status not in (400, 404) and not is_model_not_ready(exc):
                    raise
                raise AdmissionError(f"the policy cannot run it: {exc}") from None
            if not evaluation.ended:
                self.wait_for_calibration(slot)
                return False
            artifact = evaluation.model_artifact_id
            if None not in (artifact, serving) and artifact != serving:
                # A person activated it after the round that started the evaluation opened. When the person went back
                # since, only the answer shows it. The next round knows the version that serves then.
                print(f"the calibration of {self.name(slot)} starts again: it ran on {artifact}, not on {serving}")
                self.start_calibration(slot, artifact)
                self.wait(slot, is_change=True)
                return False
            rows = evaluation.tasks
            rollouts = rows[0]["rollouts"] if rows else [{"score": None, "error": evaluation.error}]
            if not self.calibration.take(calibration, rollouts):
                break
            # Rollouts that ended late still count, and no more start.
            self.check_time(slot)
        rewards = ", ".join(f"{reward:.2f}" for reward in calibration["rewards"])
        print(f"the rewards of the calibration of {self.name(slot)}: {rewards or 'none'}")
        defect = self.calibration.defect(calibration)
        if defect is not None:
            raise AdmissionError(defect)
        return True

    def start_calibration(self, slot: dict[str, Any], artifact: str | None) -> None:
        """Start the calibration of ``slot`` with the version ``artifact``, without the rewards of another version: those
        of two are no pass rate of either. One that starts again keeps its end, however often that happens."""
        earlier = slot["calibration"]
        slot["calibration"] = self.calibration.new(artifact)
        slot["evaluations"] += 1
        if earlier is not None:
            slot["calibration"]["until"] = earlier["until"]
            self.check_time(slot)

    def wait_for_calibration(self, slot: dict[str, Any]) -> None:
        """Set the next look at a calibration, whose time must not be up."""
        self.check_time(slot)
        self.wait(slot, is_change=False)

    def check_time(self, slot: Mapping[str, Any]) -> None:
        """Refuse the variant once the time of its calibration is up: the artifact of a job can wait for it."""
        if time.time() >= slot["calibration"]["until"]:
            raise AdmissionError("the policy's rollouts did not end in time, so its pass rate is not known")

    def accept(self, slot: dict[str, Any]) -> None:
        """End ``slot`` with the task that passed last."""
        slot.update(task=slot["passed"]["task"], benchmark=slot["passed"]["benchmark"])
        self.end(slot, "variant")

    def wait(self, slot: dict[str, Any], *, is_change: bool) -> None:
        """Set the time of the next look: soon after a change, and later each time while nothing happens."""
        slot["pause"] = FIRST_PAUSE if is_change else min(LONGEST_PAUSE, slot["pause"] * 2)
        slot["after"] = time.time() + slot["pause"]

    def start(self, slot: dict[str, Any]) -> None:
        name, files = self.parent(slot)
        parent = slot["parent"]
        variant = (PROMPTS / "variant.md").read_text(encoding="utf-8")
        variant = variant.format(**{**parent, "parent": name}, why=REASONS[parent["direction"]])
        environment = {path: data for path, data in files.items() if path.startswith("environment/")}
        slot.update(is_open=True, until=time.time() + LOST_SECONDS)
        self.designer.start(
            self.name(slot),
            {
                "inputs/variant.md": variant,
                **{f"inputs/parent/{path}": data for path, data in files.items()},
                # A seed's image and fixtures are where a variant of it starts.
                **{f"workspace/task/{path}": data for path, data in environment.items()},
            },
            PROMPT.format(direction=parent["direction"]),
            (PROMPTS / "rules.md").read_text(encoding="utf-8").format(max_checks=self.max_checks),
        )
        slot["stage"] = "runs"
        self.wait(slot, is_change=True)

    def look(self, slot: dict[str, Any]) -> None:
        """Take the end of the run, or answer the check that the agent asked for once its evaluations ended. Each look
        gives the sandbox its whole life again, so it also comes while a check runs."""
        check = slot["answered"] + 1
        look = self.designer.look(self.name(slot), check)
        if look.end is not None:
            self.take_end(slot, look.end)
            return
        is_new = look.request is not None and slot["candidate"] is None
        result = None
        if look.request is not None:
            result = self.new_check(slot, look.request) if is_new else self.checked(slot)
        if result is not None:
            used = slot["used"] + bool(result["ran"])
            document = {"state": "done", "check_id": check, **result, "checks_left": self.max_checks - used}
            self.designer.answer(self.name(slot), check, document)
            slot.update(answered=check, used=used, candidate=None)
        self.wait(slot, is_change=is_new or result is not None)

    def new_check(self, slot: dict[str, Any], request: str) -> dict[str, Any] | None:
        """Start the check that the agent asked for, or give its result when none can run."""
        if slot["used"] >= self.max_checks:
            return {"ran": False, "error": f"all {self.max_checks} checks are used; finish with the task as it stands"}
        try:
            self.register(slot, self.admitted(slot, json.loads(request)))
        except TokenHeldError:
            print(f"{self.name(slot)}: {TOKEN_WARNING}")
            return {"ran": False, "passed": False, "error": TOKEN_REFUSAL}
        except (ValueError, RecursionError) as exc:
            # The document is no JSON, or no task.
            return {
                "ran": True,
                "passed": False,
                "stage": "authoring",
                "errors": self.designer.redacted(str(exc))[:ERROR_CHARACTERS],
            }
        return self.checked(slot)

    def admitted(self, slot: Mapping[str, Any], document: object) -> dict[str, str]:
        """The files of the variant that ``document`` holds, with its ``task.toml``. Every task that Reef gets from an
        agent comes through here. ``TokenHeldError`` when a name or a text of ``document`` holds the token."""
        with reading_agent_text():
            # As JSON of the decoded document: the agent can write a request in which escapes hide the token.
            if self.designer.token in json.dumps(document):
                raise TokenHeldError("the task holds the token of Claude Code")
        name, stored = self.parent(slot)
        with reading_agent_text():
            parent = {path: data.decode(errors="replace") for path, data in stored.items()}
            files = task_files(document)
            if content_of(files) == content_of(parent):
                raise AdmissionError("the task is the same as its parent")
            config = tomllib.loads(parent["task.toml"])
            seed = (config.get("metadata") or {}).get("seed_task", name)
            metadata = {"parent_task": name, "variant": slot["parent"]["direction"], "seed_task": seed}
            return {**files, "task.toml": task_toml(config, metadata)}

    def register(self, slot: dict[str, Any], files: Mapping[str, str]) -> None:
        """Store the task ``files`` as the slot's candidate. Nothing trains on it."""
        digest = digest_of(files)
        with tempfile.TemporaryDirectory(prefix="autoenvscaling-") as directory:
            root = Path(directory) / f"variant-{slot['number']:05d}"
            try:
                for path, text in files.items():
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).write_text(text, encoding="utf-8")
            except (OSError, ValueError) as exc:
                # The agent can write a request by hand, with a file and a directory of one name or a text that is none.
                raise AdmissionError(f"the files of the task cannot be written: {exc}") from None
            try:
                made = self.reef.register_tasks(key=f"variant-{slot['number']}-{digest}", directories=[root])
            except ReefClientError as exc:
                if exc.status not in (400, 413):
                    raise
                raise AdmissionError(f"Reef takes no such task: {exc}") from None
        task = made.tasks[root.name]
        slot["candidate"] = {"digest": digest, "benchmark": made.name, "task": task, "attempt": 1}
        self.new_evaluation(slot)

    def new_evaluation(self, slot: dict[str, Any]) -> None:
        slot["candidate"].update(evaluation=slot["evaluations"], agent="oracle", oracle=None)
        slot["evaluations"] += 1

    def checked(self, slot: dict[str, Any]) -> dict[str, Any] | None:
        """The result of the candidate's check, or None while it runs: its solution must score 1, then doing nothing
        below 1."""
        candidate = slot["candidate"]
        while True:
            agent = candidate["agent"]
            try:
                evaluation = self.reef.evaluate(
                    key=f"variant-{slot['number']}-{candidate['digest']}-{candidate['evaluation']}-{agent}",
                    harness=agent,
                    benchmark=candidate["benchmark"],
                    task_names=[candidate["task"]],
                )
            except ReefClientError as exc:
                if exc.status not in (400, 404):
                    raise
                return {"ran": False, "error": f"the task is gone: {exc}"[:ERROR_CHARACTERS]}
            if not evaluation.ended:
                return None
            rows = evaluation.tasks
            if not rows:
                return {"ran": False, "error": f"the evaluation did not run: {evaluation.error}"[:ERROR_CHARACTERS]}
            score, error = rows[0]["rollouts"][0]["score"], rows[0]["rollouts"][0]["error"]
            rewards = {"oracle_reward": candidate["oracle"], "nop_reward": None, f"{agent}_reward": score}
            why = f"; the trial ended with {self.designer.redacted(error)[-ERROR_CHARACTERS:]}" if error else ""
            if agent == "oracle" and score is not None and score >= 1:
                candidate.update(agent="nop", oracle=score)
                continue
            reason = ""
            if agent == "oracle":
                reason = f"the reference solution scored {score}, not 1{why}"
            elif score is None or score >= 1:
                reason = f"doing nothing scored {score}, not below 1{why}"
            else:
                slot["passed"] = {name: candidate[name] for name in ("digest", "task", "benchmark")}
            return {"ran": True, "passed": not reason, "stage": "oracle", **rewards, "reason": reason}

    def take_end(self, slot: dict[str, Any], end: Mapping[str, Any]) -> None:
        """Take the task that the run left: refuse it, accept it when it is the last one that passed, or check it."""
        try:
            files = self.admitted(slot, end["task"])
        except TokenHeldError:
            raise
        except AdmissionError:
            # A run that failed leaves no whole task, and its failure is the reason then.
            self.designer.check_end(end)
            raise
        self.designer.check_end(end)
        defect = None if self.references is None else self.references.defect(files["instruction.md"])
        if defect is not None:
            if self.is_refusing:
                raise AdmissionError(defect)
            print(f"the contamination check found in {self.name(slot)}: {defect}")
        if slot["passed"] is not None and slot["passed"]["digest"] == digest_of(files):
            self.pass_checks(slot)
            return
        # The check of the same task can still run, as when the time of the agent was up.
        if slot["candidate"] is None or slot["candidate"]["digest"] != digest_of(files):
            self.register(slot, files)
        slot.update(stage="last", pause=FIRST_PAUSE)
        self.check_last(slot)

    def check_last(self, slot: dict[str, Any]) -> None:
        """Accept the finished task once its check passes. A check without a score runs again: the sandboxes may be
        down."""
        candidate = slot["candidate"]
        result = self.checked(slot)
        if result is None:
            self.wait(slot, is_change=False)
        elif result.get("passed"):
            self.pass_checks(slot)
        elif result.get(f"{candidate['agent']}_reward") is None and candidate["attempt"] < CHECK_ATTEMPTS:
            candidate["attempt"] += 1
            self.new_evaluation(slot)
            slot["after"] = time.time() + OUTAGE_SECONDS
        else:
            self.end(slot, "variant_refused", result.get("reason") or result["error"])


def is_model_not_ready(refusal: ReefClientError) -> bool:
    """Whether Reef refuses an evaluation of the model that serves, because its active version has not loaded yet."""
    return refusal.status == 409 and reef_refusal(refusal)[0] == "model_not_ready"


def reef_refusal(refusal: ReefClientError) -> tuple[str, str]:
    """The code and the message of Reef's JSON error body ``{"error": {"code", "message", ...}, "request_id"}``.

    Recognizes the legacy ``model_not_ready:`` text prefix for rollback compatibility. Any other body gives an empty
    code and the whole body as the message.
    """
    try:
        body = json.loads(refusal.body)
    except ValueError:
        if refusal.body.startswith("model_not_ready:"):
            return "model_not_ready", refusal.body.removeprefix("model_not_ready:").strip()
        return "", refusal.body
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and isinstance(error.get("code"), str) and isinstance(error.get("message"), str):
        return error["code"], error["message"]
    if refusal.body.startswith("model_not_ready:"):
        return "model_not_ready", refusal.body.removeprefix("model_not_ready:").strip()
    return "", refusal.body
