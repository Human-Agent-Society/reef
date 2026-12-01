Write a harness method
======================

A harness method edits an agent's harness tree into a candidate, once for each job of a harness recipe.
It is the ``algorithm`` of the recipe: the class that the training service runs.
Reef checks and evaluates the candidate; the activation rule decides whether it serves.
`Harness evolution settings <../reference/configuration-settings.rst#harness-evolution>`__ lists the keys below.

This page is the reference of the classes. `Example: GEPA <example-gepa.rst>`__ and
`Example: ReasoningBank <example-reasoning-bank.rst>`__ each go through a whole method.

The recipe class of a method
----------------------------

A method's recipe subclasses ``HarnessEvolutionRecipe`` and names one class for each service
(`A recipe that evolves a harness <write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__). GEPA's recipe
(`recipes/gepa/recipe.py <../../recipes/gepa/recipe.py>`__) names its own jobs class, its method and its
publication policy, and keeps the default report type and samples class. A deployment selects the recipe class in
``recipe.implementation``, and gives the method's own settings in ``recipe.config.evolution.method.config``.

A method without a recipe class of its own runs with the base class: the deployment selects
``reef.recipe.harness:HarnessEvolutionRecipe`` and names the method in ``recipe.config.evolution.method``, as the
example below does.

What you implement
------------------

Method
~~~~~~

- **Hook:** ``Method.run(job)``; set ``runs_agent = True`` to use the coding agent.
- **Called by:** the `training service <../reference/services.rst#training>`__, once for each job, in a new workspace.
- **Selected by:** the recipe's attribute ``algorithm``, or ``recipe.config.evolution.method`` with the base recipe.
- **Contract:** `contract.py <../../reef/train/harness_backend/contract.py>`__ and
  `workspace.py <../../reef/train/harness_backend/workspace.py>`__.
  A method that is only prompts uses ``AgentMethod`` and its `agent protocol <../../reef/train/harness_backend/agent/protocol.md>`__.

Publication policy
~~~~~~~~~~~~~~~~~~

- **Hook:** a subclass of ``ComparePolicy``, ``FloorPolicy`` or ``NoEvaluationPolicy``. ``setting_defaults`` gives
  the class's own defaults of the ``evolution.evaluation`` settings, and ``decide(candidate, evaluation)`` says
  whether the job keeps the tree.
- **Called by:** the training service, in each job, after ``Method.run`` made a tree.
- **Selected by:** the recipe's attribute ``evaluation``, as the default of
  ``recipe.config.evolution.evaluation.policy``. A deployment that sets another policy name gets the built-in
  policy of that name.
- **Contract:** `policy.py <../../reef/evaluation/harness/policy.py>`__.

Task scorer
~~~~~~~~~~~

- **Hook:** ``TaskScorer.score(task, result)``; a model judge also overrides ``score_with_models``.
- **Called by:** the training service, for each evaluation run.
- **Selected by:** ``recipe.config.evolution.evaluation.scorer``.
- **Contract:** `scoring.py <../../reef/evaluation/harness/scoring.py>`__.

Task collector
~~~~~~~~~~~~~~

- **Hook:** ``TaskCollector.collect(samples)``: the trace prompts that become evaluation tasks.
- **Called by:** the training service, in each job, when ``evolution.evaluation.collect_failures`` is true.
  Without a collector, every trace prompt is a candidate.
- **Selected by:** ``recipe.config.evolution.evaluation.collector``.
- **Contract:** `tasks.py <../../reef/evaluation/harness/tasks.py>`__.

A minimal example
-----------------

A method that asks the served model for a pi extension for failed traces, and a scorer for the task below:

.. code:: python

   from reef.core.prompts import untrusted_text
   from reef.evaluation.harness import TaskScorer
   from reef.harness.runs.trajectory import final_assistant_text
   from reef.harness.tree import TreePatch
   from reef.train.harness_backend import Method, MethodJob


   class AddTool(Method):
       def run(self, job: MethodJob) -> None:
           workspace = job.workspace
           failing = [trace for trace in workspace.traces() if trace.score is not None and trace.score < 1.0]
           if not failing:
               workspace.write_output("No failing traces.")
               return
           traces = "\n\n".join(f"Task: {trace.task}\nReply: {trace.reply}" for trace in failing)
           prompt = (
               "Write one pi extension that uses pi.registerTool to help with these failures. "
               "Return only the TypeScript source.\n\n" + untrusted_text(traces)
           )
           code = job.services.models.served.chat([{"role": "user", "content": prompt}])
           name = f"extensions/tool-{workspace.step}.ts"
           workspace.write_tree(workspace.tree().apply(TreePatch({name: code.strip() + "\n"})))
           workspace.write_output(f"Proposed {name}.")


   class ExactAnswer(TaskScorer):
       def score(self, task, result):
           text = final_assistant_text(result.trajectory) or ""
           return 1.0 if text.strip().endswith("2880067194370816120") else 0.0

The deployment; ``review_kinds: [extension]`` makes a person activate each tree that changes an extension:

.. code:: yaml

   recipe:
     implementation: reef.recipe.harness:HarnessEvolutionRecipe
     config:
       evolution:
         adapter: pi
         seed: methods/seed
         method: methods.add_tool:AddTool
         evaluation:
           tasks:
             - "Compute fib(90) exactly. Reply with the integer alone on the last line."
           scorer: methods.scoring:ExactAnswer
           policy: compare
   activation:
     module: always
     config:
       review_kinds: [extension]
   inference:
     upstream-url: ${REEF_UPSTREAM_URL}
     upstream-model: qwen3-8b

Rules
-----

- Write only files that a part of the adapter takes; ``workspace.host()["parts"]`` lists them.
- An unchanged or invalid tree skips the job. An exception fails it, and Reef keeps none of its changes.
- ``workspace.step`` counts ended jobs, failed ones included, plus one. A retry keeps its step: ignore history at or after it.
- Wrap trace text in ``untrusted_text``, and keep credentials out of tree files.
- The per-client cap of collected prompts reads ``x-reef-tag-client``, a tag that clients set themselves.
- Under ``always``, a change to a part with ``review: true`` (``native_loop``, ``program``) waits for a person.

Test it
-------

Call ``run`` on a ``Workspace.create`` workspace with a fake model, as `ACE's tests <../../tests/recipes/ace/test_ace.py>`__ do.
Then run ``reef serve -c CONFIG`` with the ``methods`` package importable.
