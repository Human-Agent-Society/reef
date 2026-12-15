"""The service contracts of Reef: every service, every work queue between them, and what a recipe adds to each.

A deployment runs seven services (``reef.execution.workers.SERVICE_NAMES``). ``reef serve`` runs all of them in one
process. ``reef serve --service NAME`` runs one (``reef.deploy.server.services``). Services exchange work through
shared queues. Split services can send queue operations to Data over HTTP instead of using the local SQL queue.
With ``data.url``, the recipe code that control runs reads a scenario's task stores through the data
service's routes, so those reads load the data service, not control. ``SERVICES`` says
what each service does, which HTTP routes it answers, which stores it uses and what a recipe adds to it. ``QUEUES``
holds the contract of every queue (``reef.storage.coordination.contracts.QueueContract``): its items, who adds them
and who runs them.

``reef serve`` also starts processes that are not services (``reef.deploy``): a local inference engine, the
processes of a training backend, and the generator. The generator uses no store and no queue; the recipe's task
generator calls its HTTP API (``reef.samples.generator``). So it has no contract here.

The services reference of the documentation, ``docs/reference/services.rst``, is generated from this module
(``.github/scripts/check_service_reference.py``), and ``tests/contributing/test_service_reference.py`` checks that
it lists every service and every queue.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.control.operations.harness_imports import HARNESS_SYNC_CONTRACT
from reef.control.workers.scenario_deletes import SCENARIO_DELETES_CONTRACT
from reef.core.values import require_text
from reef.evaluation.service.worker import EVALUATIONS_CONTRACT
from reef.execution.workers import SERVICE_NAMES
from reef.samples.service.worker import SAMPLES_CONTRACT
from reef.storage.coordination.contracts import QueueContract
from reef.storage.coordination.recipe_commands import RECIPE_COMMAND_CONTRACT
from reef.storage.coordination.served_models import INFERENCE_OWNER_CONTRACT, SERVING_CONTRACT
from reef.storage.data.queue import DATA_CONTRACT, DATA_SYNC_CONTRACT
from reef.train.service.worker import CHECKS_CONTRACT, JOBS_CONTRACT
from reef.train.training_requests import TRAINING_REQUESTS_CONTRACT


@dataclass(frozen=True)
class ServiceContract:
    """What one service does and what it needs, in the words of a person who deploys or extends Reef.

    Values: ``name`` is one of ``SERVICE_NAMES``. ``summary`` says in one sentence what the service does. ``http``
    says which HTTP routes it answers, and names the API pages that describe them; every service also answers
    ``GET /healthz``. ``stores`` names the parts of the shared store and the files that it reads or writes.
    ``recipe`` says what a recipe adds to the service, or is empty when a recipe adds nothing. ``lease`` says whether
    it needs the control lease. ``scaling`` says how many copies can run and what happens when one stops. Each text
    is plain, non-empty English except ``recipe``.

    Purpose: ``SERVICES`` holds one for each service; the services reference is generated from them. The queues that
    a service takes work from and adds work to come from the queue contracts (``takes``, ``adds``), not from here.
    """

    name: str
    summary: str
    http: str
    stores: tuple[str, ...]
    recipe: str
    lease: str
    scaling: str

    def __post_init__(self) -> None:
        if self.name not in SERVICE_NAMES:
            raise ValueError(f"{self.name!r} is not a service; the services are {SERVICE_NAMES}")
        for text, name in (
            (self.summary, "summary"),
            (self.http, "http"),
            (self.lease, "lease"),
            (self.scaling, "scaling"),
        ):
            require_text(text, name)
        if not self.stores:
            raise ValueError(f"service {self.name} names the stores that it uses")

    def takes(self, queues: tuple[QueueContract, ...]) -> tuple[QueueContract, ...]:
        """The queues of ``queues`` whose items this service runs."""
        return tuple(queue for queue in queues if self.name in queue.consumers)

    def adds(self, queues: tuple[QueueContract, ...]) -> tuple[QueueContract, ...]:
        """The queues of ``queues`` that this service adds items to."""
        return tuple(queue for queue in queues if self.name in queue.producers)


SERVICES: tuple[ServiceContract, ...] = (
    ServiceContract(
        name="control",
        summary=(
            "Owns the scenarios: it accepts records and reports, runs the trainers, commits new versions, decides "
            "which version serves, and queues work for the other services. Each trainer reads the new records, "
            "groups them into record sets, and turns the samples of the sets into training jobs."
        ),
        http=(
            "The Reef API: scenarios, records and reports, training requests, artifacts, evaluations and status "
            "(HTTP API reference), and the harness routes. In one process with other services, it also answers "
            "their routes."
        ),
        stores=(
            "scenario storage: records, commits and settings",
            (
                "task stores: writes a generated-task trainer's results; its recipe code reads them through the data "
                "service when the deployment sets data.url"
            ),
            "data store: samples and training job data",
            "artifact repository: commits and activation",
            "coordination store: served models, the control lease and the work queues",
        ),
        recipe=(
            "The report type (``Recipe.report``), the samples class's choices of which records form a set "
            "(``Recipe.samples``), when a generated-task recipe runs a task generation round, and the class "
            "that makes the data of a job (``Recipe.jobs``). The scenario's activation rule, from its recipe, "
            "decides whether a new version serves."
        ),
        lease="Needs the control lease. Standbys wait for it; an instance that loses it stops.",
        scaling=(
            "One active instance and any number of standbys. A standby takes over within 10 seconds after a normal "
            "stop, and after a crash when the 30-second control lease runs out."
        ),
    ),
    ServiceContract(
        name="inference",
        summary=(
            "Starts the engines for the versions that each scenario serves, answers model requests, and appends a "
            "record for each request."
        ),
        http=(
            "The model routes: ``/v1/*``, ``/reef/scenarios/{scenario}/v1/*`` and the artifact and evaluation model routes "
            "(Inference API), and the inference status and target of each scenario."
        ),
        stores=(
            "coordination store: reads served models; the engine owner writes them",
            "scenario storage: appends records",
            "artifact repository: stages snapshots in ``storage.artifact-cache-dir``",
        ),
        recipe="The artifact components (``reef.control.scenario.live_objects.scenario_components``): what a version holds and how to load it.",
        lease="No control lease. One replica holds the ``inference-owner`` item and starts the engines.",
        scaling=(
            "Any number of replicas answer requests. One of them owns the engines; when it stops, another replica "
            "takes the ``inference-owner`` item and starts the engines of each scenario again."
        ),
    ),
    ServiceContract(
        name="samples",
        summary=(
            "Makes the samples of the record sets that control formed, with the samples class that control names, "
            "and runs the task generation rounds of a generated-task trainer. It keeps nothing between items. In a "
            "process that also runs control, control makes the samples of a class that calls no model itself."
        ),
        http="None besides ``GET /healthz``.",
        stores=(
            "scenario storage: reads the records and the task stores of each item's scenario",
            "task store: a round writes the candidates and publishes the tasks that it generated",
            "data store: reads the records that a scenario uses from other scenarios",
        ),
        recipe=(
            "The samples class (``Recipe.samples``): its ``make_samples``, a judge that it calls there, and the task "
            "generator of a generated-task recipe. The class and the generator must be importable in the process."
        ),
        lease="No control lease.",
        scaling=(
            "Any number of replicas. They share the ``make_samples`` and ``generate_tasks`` items; the "
            "``generate_tasks`` items of one trainer run one at a time."
        ),
    ),
    ServiceContract(
        name="training",
        summary="Runs training jobs and the checks before them on the training backend, and saves checkpoints.",
        http="None besides ``GET /healthz``.",
        stores=(
            "data store: reads the data of each job",
            "task files: the tasks of task jobs",
            "artifact repository: reads the start snapshot and writes checkpoint files",
        ),
        recipe=(
            "The algorithm that trains each job (``WeightTrainingRecipe.algorithm``), or, for harness evolution, the "
            "method (``HarnessEvolutionRecipe.algorithm``), the publication policy "
            "(``HarnessEvolutionRecipe.evaluation``), the task scorer and the task collector."
        ),
        lease="No control lease.",
        scaling=(
            "``training.max-jobs`` jobs at once for each training component in each process. When a worker stops, the "
            "next one continues the job from its checkpoints."
        ),
    ),
    ServiceContract(
        name="evaluation",
        summary=(
            "Runs the evaluation rollouts of candidate versions in sandboxes and scores them. It asks inference to "
            "serve each candidate."
        ),
        http="None besides ``GET /healthz``.",
        stores=(
            "scenario storage: reads the scenario of each rollout",
            "data store: writes evaluation calls and trajectories",
            "artifact repository: reads task files",
        ),
        recipe="Nothing. The deployment selects the trial observer and the task template builder.",
        lease="No control lease.",
        scaling=(
            "``evaluation.max-sandboxes`` rollouts at once in each process. ``evaluation.on-stop`` says whether a stopping "
            "worker gives its rollouts back or lets them finish."
        ),
    ),
    ServiceContract(
        name="data",
        summary=(
            "Stores the data items of each user: uploads, imports and exports, sets and collections. It also "
            "answers the read routes of each scenario."
        ),
        http=(
            "The data routes ``/reef/namespaces/{owner}/*`` (Data API), artifact files, the scenario read routes "
            "and the recipe snapshot and command queue. Split services use the optional REST APIs under ``/internal/v1``."
        ),
        stores=(
            "data store: items, sets and collections",
            "scenario storage: reads, and copies records",
            "artifact repository: reads artifact files",
        ),
        recipe="Nothing.",
        lease=(
            "No control lease. Queuing a recipe command does not wait for Control. "
            "Data writes that sync a scenario wait up to 30 seconds for Control."
        ),
        scaling="Any number of replicas.",
    ),
    ServiceContract(
        name="harness",
        summary="Answers the harness client: it gives the current harness tree and queues the trees that clients send back.",
        http="The harness routes ``/reef/harness*`` (Harness API).",
        stores=("scenario storage and artifact repository: reads commits and artifacts",),
        recipe=(
            "Whether the scenario's recipe trains a harness: the service answers a scenario whose recipe trains "
            "none with 404. The deployment's ``harness`` section selects the adapter."
        ),
        lease="No control lease. An import waits up to 30 seconds for control to commit it.",
        scaling="Any number of replicas.",
    ),
)

#: The contract of every work queue, in the order that work flows: serving, samples, training, evaluation, then the
#: queues of the data and harness services and of scenario deletes. Each queue's module defines its contract.
QUEUES: tuple[QueueContract, ...] = (
    SERVING_CONTRACT,
    INFERENCE_OWNER_CONTRACT,
    SAMPLES_CONTRACT,
    TRAINING_REQUESTS_CONTRACT,
    JOBS_CONTRACT,
    CHECKS_CONTRACT,
    EVALUATIONS_CONTRACT,
    DATA_CONTRACT,
    DATA_SYNC_CONTRACT,
    RECIPE_COMMAND_CONTRACT,
    HARNESS_SYNC_CONTRACT,
    SCENARIO_DELETES_CONTRACT,
)

__all__ = ["QUEUES", "SERVICES", "ServiceContract"]
