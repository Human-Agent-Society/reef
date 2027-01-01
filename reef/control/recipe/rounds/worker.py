"""The evaluation service's worker of recipe rounds: it runs each round of a recipe run as a Harbor trial (RFC #2370).

Control's round loop (``reef.control.recipe.rounds.loop``) queues one item for each attempt of a
round. ``RoundTrialWorker`` takes it, unpacks the recipe directory from the deployment's recipe sources, writes the
round's Harbor task with the files that the previous round carried, mints the round's two tokens, runs the trial, and
answers what the scripts left and printed (``RoundTrialResult``). The tokens are made here from the deployment's
service tokens and never stored, also when a script prints them: control checks them the same way.
"""

from __future__ import annotations

import base64
import io
import logging
import posixpath
import tarfile
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

from reef.control.recipe.rounds.loop import TOKEN_GRACE_SECONDS
from reef.control.recipe.sources import RecipeSourceError, RecipeSources, unpack_source
from reef.core.http.auth import RoundCredential, RoundPhase, round_token_for
from reef.core.http.public import EVALUATION, NAMED_MODELS, ROUND
from reef.core.recipe_rounds.manifest import RecipeManifest, RecipeManifestError, read_recipe_manifest
from reef.core.recipe_rounds.round_task import RoundContext, RoundNetwork, RoundTaskError, write_round_task
from reef.core.work.evaluation import round_work_of
from reef.core.work.inference import SERVE_KIND_CONTRACT
from reef.core.work.recipe_rounds import MAX_CARRY_CHARACTERS, RECIPE_ROUNDS_QUEUE, RoundTrialResult, RoundWork
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox.round_machine import RoundTrials
from reef.execution.sandbox.round_output import HiddenValues, read_round_output
from reef.execution.sandbox.round_trial import RoundTokens, RoundTrialError
from reef.execution.workers import QueueWorker, WorkerStoppedError
from reef.protocol.base import JsonValue
from reef.storage.coordination.served_models import ServingStatus
from reef.storage.coordination.work_queue import WorkItem, WorkLeaseLostError, WorkQueue, WorkRefusedError

logger = logging.getLogger(__name__)

#: The seconds that a round's Harbor run may take beyond the timeouts of its two scripts: the sandboxes start, the
#: images build, and Harbor collects the carried files. The round's tokens last longer than this beyond the timeouts
#: (``TOKEN_GRACE_SECONDS`` of ``reef.control.recipe.rounds.loop``).
TRIAL_OVERHEAD_SECONDS = 900.0
#: How often the watcher of a running round looks whether its lease or its worker stopped.
STOP_CHECK_SECONDS = 1.0


def pack_carry(carried: Mapping[PurePosixPath, Path]) -> str | None:
    """The base64 of the gzip tar of ``carried``, each copy under its carry path, an absolute container path, without
    its leading ``/``; None when nothing is carried. ``ValueError`` when the text is longer than
    ``MAX_CARRY_CHARACTERS``: the round carries too much."""
    if not carried:
        return None
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path, copy in sorted(carried.items()):
            archive.add(copy, arcname=str(path).lstrip("/"))
    text = base64.b64encode(buffer.getvalue()).decode("ascii")
    if len(text) > MAX_CARRY_CHARACTERS:
        raise ValueError(f"the round carries {len(text)} characters of base64; the limit is {MAX_CARRY_CHARACTERS}")
    return text


def carry_link_target(path: PurePosixPath, links: Mapping[PurePosixPath, str]) -> PurePosixPath | None:
    """Resolve parent components in the archived tree. The host must never resolve a container path."""
    target = path.parent / links[path]
    if ".." not in target.parts:
        return target
    # The tar data filter normalizes link names. Resolve intervening aliases first so
    # alias/../value keeps the parent of the alias destination, even for a later member.
    current = PurePosixPath("/")
    pending = list(reversed(target.parts[1:]))
    followed = 0
    while pending:
        part = pending.pop()
        if part == "..":
            current = current.parent
        elif current / part in links and pending:
            followed += 1
            if followed > 40:
                return None
            replacement = current / links[current / part]
            current = PurePosixPath("/")
            pending.extend(reversed(replacement.parts[1:]))
        else:
            current /= part
    return current


def unpack_carry(text: str | None, carry: Iterable[PurePosixPath], directory: Path) -> dict[PurePosixPath, Path]:
    """Unpack the carried files of ``text`` (``pack_carry``) into ``directory``, and map each path of ``carry``, an
    absolute container path, that it holds to its copy. A member outside the carry paths, or one that leaves
    ``directory``, is refused with ``ValueError``."""
    if text is None:
        return {}
    allowed = set(carry)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(text)), mode="r:gz") as archive:
        entries = archive.getmembers()
        links = {PurePosixPath("/", entry.name): entry.linkname for entry in entries if entry.issym()}
        members = []
        for member in entries:
            path = PurePosixPath("/", member.name)
            if ".." in path.parts or not any(path == root or root in path.parents for root in allowed):
                raise ValueError(f"the carried files hold {member.name}, outside the recipe's carry paths")
            if member.issym():
                # Interpret links in the container's tree. Never dereference a
                # container path on the host, even when unpacking an older round.
                target = carry_link_target(path, links)
                if target is None:
                    logger.warning("skipping carried link %s: too many symbolic links", member.name)
                    continue
                if not any(target == root or root in target.parents for root in allowed):
                    logger.warning("skipping carried link %s: target outside carry paths", member.name)
                    continue
                member = member.replace(linkname=posixpath.relpath(target, path.parent))
            members.append(member)
        archive.extractall(directory, members=members, filter="data")
    copies = {path: directory / str(path).lstrip("/") for path in allowed}
    return {path: copy for path, copy in copies.items() if copy.is_symlink() or copy.exists()}


def round_routes_url(recipe_api_url: str, scenario: str) -> str:
    """The base URL of the round routes of ``scenario`` at control's ``recipe_api_url``: what a round's scripts get
    as ``REEF_RECIPE_API_URL``, so they need not know their scenario's name."""
    return recipe_api_url.rstrip("/") + ROUND.format(scenario=urllib.parse.quote(scenario, safe=""))


def served_model_url(served_url: str, scenario: str) -> str:
    """The base URL of the unrecorded calls to the model that ``scenario`` serves, at the ``served_url`` of the model
    routes: what ``src`` gets as ``REEF_MODEL_GATEWAY_URL``. An OpenAI client takes it with ``/v1``, an Anthropic
    client as it is."""
    return served_url.rstrip("/") + EVALUATION.format(scenario=urllib.parse.quote(scenario, safe=""))


def named_models_url(served_url: str, scenario: str) -> str:
    """The base URL of the calls of ``scenario``'s rounds to the models of ``inference.models``, at the
    ``served_url`` of the model routes: what ``src`` gets as ``REEF_MODELS_URL``. A script adds ``/<name>``, and an
    OpenAI client also ``/v1``."""
    return served_url.rstrip("/") + NAMED_MODELS.format(scenario=urllib.parse.quote(scenario, safe=""))


class RoundTrialWorker(QueueWorker):
    """The worker of the round trials of one evaluation process.

    Values: as ``QueueWorker``, on ``RECIPE_ROUNDS_QUEUE``. ``sources`` holds the recipe directories, or is None in a
    deployment that keeps none. ``tokens`` are the deployment's service tokens, which key the round tokens.
    ``recipe_api_url`` is where the scripts reach control, or None. ``served_url`` is where ``src`` reaches the model
    routes, or None when they have the address of ``recipe_api_url``. ``serving`` says whether a scenario serves a
    model (``serves_model``). ``trials`` runs the Harbor trial of each round, on this host or in a sandbox of its
    own, and names the kinds of the items that the worker takes. ``work_directory`` holds a directory for each round
    while it runs.

    Each item ends with a ``RoundTrialResult``. A round that cannot run (no sources, no API URL, a missing or refused
    secret, a refused recipe or a failed Harbor run) ends with its ``error``, and control decides whether to try again;
    a lost lease or a stop of the worker stops the trial first.

    Purpose: the evaluation service's assembly starts one when the deployment keeps recipe sources.
    """

    def __init__(
        self,
        queue: WorkQueue,
        *,
        sources: RecipeSources | None,
        tokens: Iterable[str],
        recipe_api_url: str | None,
        served_url: str | None,
        serving: ServingStatus,
        trials: RoundTrials,
        work_directory: Path,
        worker_id: str,
        poll_seconds: float = 1.0,
    ) -> None:
        super().__init__(queue, RECIPE_ROUNDS_QUEUE, trials.kinds, worker_id=worker_id, poll_seconds=poll_seconds)
        self.sources = sources
        self.tokens = tuple(tokens)
        self.recipe_api_url = recipe_api_url
        self.served_url = served_url
        self.serving = serving
        self.trials = trials
        self.work_directory = work_directory

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        work = round_work_of(item)
        scope = ProcessScope()
        done = threading.Event()

        def stop_when_asked() -> None:
            # A lost lease or a stopping worker stops the round's Harbor run, and the run then ends as stopped.
            while not done.wait(STOP_CHECK_SECONDS):
                if lease_lost.is_set() or self.stopped.is_set():
                    scope.request_stop()
                    return

        watcher = threading.Thread(target=stop_when_asked, name=f"round-stop-{item.id}", daemon=True)
        watcher.start()
        binding = CURRENT_PROCESS_SCOPE.set(scope)
        try:
            result = self.run_round(item.scenario, work)
        finally:
            CURRENT_PROCESS_SCOPE.reset(binding)
            done.set()
            watcher.join()
        if lease_lost.is_set():
            raise WorkLeaseLostError(f"round item {item.id} lost its lease")
        if self.stopped.is_set():
            raise WorkerStoppedError(f"the worker stopped during round item {item.id}")
        return result.to_json()

    def run_round(self, scenario: str, work: RoundWork) -> RoundTrialResult:
        """Run the round of ``work`` of ``scenario``, and answer what it left."""
        logger.info(
            "round %s of recipe run %s of %r starts, attempt %s", work.round, work.run_id, scenario, work.attempt
        )
        if self.sources is None:
            return RoundTrialResult("this deployment keeps no recipe sources: set reef.recipe-sources")
        if self.recipe_api_url is None:
            return RoundTrialResult("the scripts cannot reach control: set reef.recipe-api-url")
        self.work_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="round-", dir=self.work_directory) as temporary:
            root = Path(temporary)
            hidden = HiddenValues()
            try:
                recipe = root / "recipe"
                recipe.mkdir()
                unpack_source(self.sources.get(work.source), recipe)
                manifest = read_recipe_manifest(recipe)
                # Measure token lifetime from trial start so waiting in the queue never burns attempts.
                # ``current_round`` rejects tokens of closed, superseded or past-deadline rounds; ``work.expires_at``
                # stays on ``RoundWork`` for earlier workers.
                tests = 0.0 if manifest.tests is None else manifest.tests.timeout_seconds
                expires_at = int(time.time() + manifest.src.timeout_seconds + tests + TOKEN_GRACE_SECONDS)
                tokens = RoundTokens(
                    self.token(scenario, work, "src", expires_at),
                    self.token(scenario, work, "tests", expires_at),
                )
                hidden = HiddenValues.of_round((tokens.src, tokens.tests), {})
                carried = unpack_carry(work.carry, manifest.carry, root / "carried")
                served_url = self.served_url or self.recipe_api_url
                reef = RoundNetwork(
                    round_routes_url(self.recipe_api_url, scenario),
                    named_models_url(served_url, scenario),
                    served_model_url(served_url, scenario) if self.serves_model(scenario) else None,
                )
                task = write_round_task(
                    recipe,
                    manifest,
                    self.context(manifest, work),
                    self.trials.script_network(reef),
                    root / "task",
                    carried,
                    image=self.trials.image,
                )
                secrets = self.trials.secrets(manifest)
                hidden = HiddenValues.of_round((tokens.src, tokens.tests), secrets)
                trial = self.trials.run(
                    task,
                    manifest,
                    tokens,
                    root / "jobs",
                    reef=reef,
                    secrets=secrets,
                    timeout_seconds=self.timeout_seconds(manifest),
                )
                output = read_round_output(root / "jobs", hidden)
                if trial.src_error is not None:
                    error = hidden.hide_in_error(f"src failed: {trial.src_error}")
                    return RoundTrialResult(error, output=output)
                return RoundTrialResult(None, trial.check, pack_carry(trial.carried), output)
            except (
                RecipeSourceError,
                RecipeManifestError,
                RoundTaskError,
                RoundTrialError,
                ValueError,
                tarfile.TarError,
            ) as exc:
                error = hidden.hide_in_error(str(exc) or type(exc).__name__)
                logger.warning("round %s of recipe run %s of %r failed: %s", work.round, work.run_id, scenario, error)
                # A Harbor run that failed or ran too long can have left the output of its scripts.
                return RoundTrialResult(error, output=read_round_output(root / "jobs", hidden))

    def finish_item(self, item: WorkItem, result: Mapping[str, JsonValue]) -> None:
        try:
            super().finish_item(item, result)
        except WorkRefusedError:
            # A data service of an earlier release refuses a result with ``output``. The round does not need it.
            if "output" not in result:
                raise
            logger.warning("the data service refused the output of round item %s; finishing without it", item.id)
            super().finish_item(item, {name: value for name, value in result.items() if name != "output"})

    def serves_model(self, scenario: str) -> bool:
        """Whether control asks inference to serve a model for ``scenario``. True also while the model starts: a call
        then answers 503. False before the scenario's first serving request, in a deployment whose runtime serves
        none, and for a scenario that serves nothing."""
        item = self.serving.current_request(scenario)
        return item is not None and SERVE_KIND_CONTRACT.payload_of(item).request is not None

    def token(self, scenario: str, work: RoundWork, phase: RoundPhase, expires_at: int) -> str:
        """The round token of ``phase`` for ``work``, expiring at ``expires_at``; ``ValueError`` in a deployment
        without service tokens."""
        credential = RoundCredential(scenario, work.run_id, work.round, work.attempt, phase, expires_at)
        token = round_token_for(self.tokens, credential)
        if token is None:
            raise ValueError("round tokens need the deployment's service tokens")
        return token

    @staticmethod
    def context(manifest: RecipeManifest, work: RoundWork) -> RoundContext:
        """The context of the round of ``work``, for the recipe of ``manifest``."""
        return RoundContext(
            recipe_name=manifest.name,
            recipe_version=manifest.version,
            round=work.round,
            attempt=work.attempt,
            start_artifact=work.start_artifact,
            serving_artifact=work.serving_artifact,
            config=work.config,
            budget=manifest.budget,
            history=work.history,
        )

    @staticmethod
    def timeout_seconds(manifest: RecipeManifest) -> float:
        """How long the round's Harbor run may take: both scripts' timeouts and ``TRIAL_OVERHEAD_SECONDS``."""
        tests = 0.0 if manifest.tests is None else manifest.tests.timeout_seconds
        return manifest.src.timeout_seconds + tests + TRIAL_OVERHEAD_SECONDS


__all__ = [
    "RoundTrialWorker",
    "named_models_url",
    "pack_carry",
    "round_routes_url",
    "served_model_url",
    "unpack_carry",
]
