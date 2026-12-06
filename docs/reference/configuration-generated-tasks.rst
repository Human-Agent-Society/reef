Generated tasks
===============

Use ``reef.recipe.generated_tasks:GeneratedTaskRecipe`` to generate Harbor tasks and train on their rollouts.
Start from the `SPADE deployment <../../recipes/beta/spade/examples/tinker/serve.yaml>`__ and its
`recipe file <../../recipes/beta/spade/examples/tinker/recipe.yaml>`__, which a scenario mounts.

Set training and evaluation splits in ``recipe.samples``. Set ``rounds: 0`` to train on previously generated tasks.
A positive ``pool-capacity`` reuses generated training tasks across jobs. Imported tasks train once.
For review thresholds and other stage options, see the `settings reference <configuration-settings.rst#recipe>`__.

Rollout job parameters
----------------------

Under ``recipe.config.job-parameters``, set an ``objective`` and the backend's rollout configuration.

- With Tinker, set ``rollout.rollouts_per_task`` to at least two.
- With Slime, use ``harbor`` for the rollout configuration and set ``training.options.n-samples-per-prompt`` for repeats.
  See `Task jobs on Slime <configuration-training.rst#task-jobs-on-slime>`__.

Both training backends exclude verifier timeouts by default. To score a timeout, set
``rollout.verifier_timeout_reward`` on Tinker or ``harbor.verifier_timeout_reward`` on Slime to a number.

Both configurations use underscore keys. The agent defaults to ``terminus-2``. Its model calls must use text chat without tools.
Set ``environment`` for the sandbox provider and ``agent_host`` if a sandboxed agent needs to reach the rollout host.

The ``generator`` section
-------------------------

Install Harbor and the sandbox provider on the generator host. With Tinker, install them on the training host too.
Docker needs a running daemon. E2B needs ``reef-infra[e2b]`` and ``E2B_API_KEY``.
Modal needs ``reef-infra[modal]``, ``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET``.

Reef starts the generator before HTTP. Select its executor with ``execution.generator``.
To implement a generator, see `Task generators <../developer-guide/write-a-recipe.rst#less-common-parts-of-a-recipe>`__.
