"""The generator: a served model writes Harbor tasks, and Reef checks them and runs their rollouts.

The generated-task samples class (``reef.samples.generated_tasks``) and the deployment's task generator
(:class:`reef.samples.generated_tasks.TaskGenerator`) run on the trainer's record selection in control, where nothing may block the
trainer and nothing should need Docker. The slow, container bound steps therefore run in the generator, a
process ``reef serve`` starts beside the Reef server when a deployment carries a ``generator`` section,
and the recipe and the task generator call it over HTTP. The generator is not a service (``reef.deploy.server.service_contracts``):
it uses no shared store and no work queue.

- ``designer``: the task contract as a prompt, the served model asked for one task through Reef (every
  proposal an inference record with a receipt), the reply parsed into the instruction, the files and a hint.
- ``harbor``: the reply held to the authoring rules, the task written with ``reef.core.tasks``, tasks
  deduplicated by content, Harbor's oracle and nop agents run through the ``harbor`` command line, a split
  per generation.
- ``terminus``: Terminus 2 for the generator's rollouts, whose rollout is still verified when the agent fills its
  context or a send-keys to its terminal fails (selected by ``import_path``; the only module here that imports
  harbor).
- ``inputs``: ``TaskGenerationRequest``, what a task generator is asked for, and the materials the designer
  reads.
- ``server``: the HTTP API and its job runner; ``client``: the same steps as asynchronous calls; ``wire``:
  the Harbor adapter for the JSON forms in ``reef.core.http.generator``. The ``generator`` section that starts the generator is parsed in
  ``reef.deploy.generator``, and ``reef.deploy.generator_process`` runs the process.

What is method policy, the prompt's experience section, the measurement arms a task asks for and the score a
proposal earns, stays with the method's task generator (``recipes/beta/spade`` is the first).
"""

from reef.samples.generator.client import (
    DuplicateTaskError,
    Generator,
    GeneratorError,
    HttpGenerator,
    ProposedTask,
    TaskNameConflictError,
    WrittenTask,
)
from reef.samples.generator.designer import (
    Designer,
    DesignerAnswer,
    DesignerError,
    DesignerReplyError,
    DesignerRequest,
    HarborReply,
    ReefDesigner,
    designer_messages,
    designer_prompt,
    parse_harbor_reply,
)
from reef.samples.generator.harbor import (
    GeneratedHarborTask,
    OracleResult,
    OracleUnavailableError,
    content_hash,
    harbor_task,
    oracle_check,
    reply_errors,
)
from reef.samples.generator.inputs import TaskGenerationRequest
from reef.samples.generator.server import (
    GeneratorRollouts,
    GeneratorServer,
    HarborChecks,
    JobRunner,
    ReadinessProbe,
    ReefGeneratorRollouts,
    TaskChecks,
    readiness_probes,
)

__all__ = [
    "Designer",
    "DesignerAnswer",
    "DesignerError",
    "DesignerReplyError",
    "DesignerRequest",
    "DuplicateTaskError",
    "GeneratedHarborTask",
    "Generator",
    "GeneratorError",
    "GeneratorRollouts",
    "GeneratorServer",
    "HarborChecks",
    "HarborReply",
    "HttpGenerator",
    "JobRunner",
    "OracleResult",
    "OracleUnavailableError",
    "ProposedTask",
    "ReadinessProbe",
    "ReefDesigner",
    "ReefGeneratorRollouts",
    "TaskChecks",
    "TaskGenerationRequest",
    "TaskNameConflictError",
    "WrittenTask",
    "content_hash",
    "designer_messages",
    "designer_prompt",
    "harbor_task",
    "oracle_check",
    "parse_harbor_reply",
    "readiness_probes",
    "reply_errors",
]
