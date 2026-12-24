"""A run of a recipe directory whose rounds follow one another on a ``ServedReef``, as on a deployment, while a client
of the scenario ``s`` samples and reports. Each round's ``src/run.py`` runs as a process, without Harbor or Docker."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from tests.support.round_scripts import REPO_ROOT, TOKEN, ServedReef
from tests.support.script_process import run_script

from reef.control.recipe.rounds.loop import RoundLoop
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.control.recipe.rounds.worker import RoundTrialWorker, named_models_url, round_routes_url, served_model_url
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.core.errors import CommitPendingError
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult
from reef.deploy.recipe_cli import pack_recipe_directory

#: The longest run of one round's script.
SCRIPT_TIMEOUT_SECONDS = 120


class RunningRounds:
    """The rounds of a run of the recipe ``recipe`` of ``recipes/`` with ``config``, on the scenario ``s`` of ``reef``.

    As a context manager, it runs each round that is due in a thread, until the block ends. The end of the block raises
    the error of a round that failed.
    """

    def __init__(self, tmp_path: Path, reef: ServedReef, recipe: str, config: Mapping[str, Any]) -> None:
        self.directory = REPO_ROOT / "recipes" / recipe / "recipe"
        self.manifest = read_recipe_manifest(self.directory)
        self.reef = reef
        self.round_file = tmp_path / "running-round.json"
        data = pack_recipe_directory(self.directory)
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        dispatcher = reef.dispatcher
        current = dispatcher.lifecycle.registry.get_or_create("s")
        target = next(row["component"] for row in current.artifact_catalog.artifacts() if row["active"])
        with dispatcher.lifecycle.access.locked("s") as current:
            scenario_recipe_runs(current).start(
                source_digest(data),
                target,
                {**self.manifest.config, **config},
                actions=self.manifest.permissions.actions,
                objectives=self.manifest.permissions.objectives,
            )
        self.loop = RoundLoop(
            dispatcher.lifecycle.registry, dispatcher.coordination.work_queue, sources, dispatcher.serving
        )
        self.stopping = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self.run_rounds, daemon=True)

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stopping.set()
        self.thread.join(SCRIPT_TIMEOUT_SECONDS + 10)
        if self.error is not None:
            raise self.error
        if self.thread.is_alive():
            raise RuntimeError("the rounds did not stop")

    def run_rounds(self) -> None:
        queue = self.reef.dispatcher.coordination.work_queue
        try:
            while not self.stopping.wait(0.05):
                try:
                    self.loop.step_scenario("s")
                except CommitPendingError:
                    # The loop decides the round again at its next step.
                    continue
                item = queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
                if item is None:
                    continue
                self.run_script(RECIPE_ROUND_KIND_CONTRACT.payload_of(item))
                queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", RoundTrialResult(None).to_json(), claim=item)
        except BaseException as error:
            self.error = error

    def run_script(self, work: Any) -> None:
        self.round_file.write_text(json.dumps(RoundTrialWorker.context(self.manifest, work).document(for_tests=False)))
        base = f"http://127.0.0.1:{self.reef.served.port}"
        credential = RoundCredential("s", work.run_id, work.round, work.attempt, "src", int(time.time()) + 600)
        environ = {
            **os.environ,
            "REEF_RECIPE_API_URL": round_routes_url(base, "s"),
            "REEF_MODELS_URL": named_models_url(base, "s"),
            "REEF_MODEL_GATEWAY_URL": served_model_url(base, "s"),
            "REEF_RECIPE_TOKEN": round_token_for(TOKEN, credential),
            "REEF_ROUND_FILE": str(self.round_file),
        }
        finished = run_script(
            [str(self.directory / self.manifest.src.entry)], env=environ, timeout=SCRIPT_TIMEOUT_SECONDS
        )
        if finished.returncode != 0:
            raise RuntimeError(f"round {work.round} failed: {finished.stderr}")
