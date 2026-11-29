Evolve your harness
===================

Use harness evolution to improve an agent's rules, skills, commands and tools while the weights stay fixed.
Each step, a method edits the tree of the training start (the head). Reef evaluates the new tree on tasks, keeps it
when it passes the publication policy, and installs the active tree on connected clients.

.. figure:: ../assets/harness-architecture-light.svg
   :alt: Agent sessions supply traces; Reef edits and evaluates trees; clients sync active trees.

Before you start
----------------

You need a Reef checkout and a model endpoint with tool-call support; no GPU. First runs: the
`harness tutorial <../getting-started/harness-tutorial.rst>`__.

Run the automated example
-------------------------

Set the endpoint and model in ``tutorials/evolve-your-harness/configs/serve.yaml``, then:

.. code:: bash

   export REEF_UPSTREAM_API_KEY=sk-...
   cd tutorials/evolve-your-harness && ./run.sh

The example grades replies to three exact-answer tasks, and each report starts a step.
To check it, read ``GET /reef/harness/artifacts``; a tied or unchanged tree keeps the current one.

Learn from live sessions
------------------------

A step starts after each scored report (``pipeline.sample2job.config.job_samples`` defaults to 1). For unscored
traffic, set ``pipeline.record2sample.module: reef.samples.traces:InferenceSamples``. For explicit instructions, send a
`manual training request <../reference/http-api-training.rst#post-reef-train>`__.
To check it, ``GET /reef/harness/artifacts`` lists a new step after a report.

Learn from uploaded tasks
-------------------------

To train and evaluate on Harbor task directories:

.. code:: yaml

   recipe:
     config:
       evolution:
         evaluation:
           imported_tasks: true
           scorer: reef.evaluation.harness:VerifierRewardScorer
           policy: compare
   pipeline:
     sample2job:
       module: reef.train.sample2job.traces:TrainTaskJobData
       config: {buffer_size: 4}

`Upload the task directories <../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__ with the scenario and a
``train`` or ``eval`` assignment, evaluation tasks first: the first train task can start a step. Reef runs each train
task once, in upload order. Task directories need Docker, ``evolution.executor: local``, and an adapter that installs
with npm, uv or git. Containers reach Reef at ``evolution.evaluation.agent_host`` (default ``host.docker.internal``;
on Linux, map it to the host gateway). To check it, a step page shows the request, patch, metrics and result.

Choose when a new tree publishes
--------------------------------

``recipe.config.evolution.evaluation.policy`` decides: ``compare`` (default) publishes a tree that beats the current
one by more than ``min_margin``; ``floor`` and ``none`` are in the
`settings <../reference/configuration-settings.rst#harness-evolution>`__. A completed run without an answer scores 0;
a run that fails for an infrastructure reason is left out. The default ``local`` executor gives no isolation (see
`harness configuration <../reference/configuration-harness.rst>`__). To check a policy, read a step page's metrics.

Use a published tree
--------------------

.. code:: bash

   reef-client harness connect --reef http://127.0.0.1:8901

This connects the agent that ``evolution.adapter`` names: Claude Code, pi, OpenCode or Codex. ``connect`` asks for
the scenario and token when needed, installs the active tree and runs the agent's command through Reef. ``sync`` merges
your changes, ``sync --discard`` drops them, and ``disconnect`` removes the install.
To check it, run ``reef-client harness status``.

Activate an inactive artifact
-----------------------------

Tree code runs with your privileges. To review new artifacts first, set ``activation.module: never`` and
`activate the ones you accept <operate.rst#set-what-a-scenario-serves>`__; an inactive artifact can still be the next
training start. ``evolution.state_dir`` keeps runs and client traces unpruned: protect it.
To check it, a new artifact shows ``active: false`` in ``GET /reef/scenarios/{scenario}/artifacts``.

Related
-------

`Recipe catalog <recipes.rst>`__, `Write a harness method <../developer-guide/write-a-harness-method.rst>`__,
`Harness adapters <../developer-guide/harness-adapters.rst>`__, `Harness API <../reference/http-api-harness.rst>`__.
