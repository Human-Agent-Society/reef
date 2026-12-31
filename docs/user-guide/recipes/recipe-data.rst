What a recipe can train on
==========================

A training job takes trajectory sets or benchmarks. A trajectory is one conversation of an agent, and a benchmark is a
named list of tasks. The data comes from one of four places:

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - Data
     - How it reaches the scenario
     - What the script does
   * - Calls of the served model
     - The agent calls the model through Reef, and `reports each run
       <../../reference/http-api-records.rst#post-reef-report>`__
     - `register_set <../../reference/recipe-script-api.rst#register-set>`__ with the IDs of the reports
   * - Responses that you wrote, or that another model gave
     - `Imported records`_
     - The same
   * - Whole conversations
     - `Uploaded trajectories`_
     - Names the set in ``sets`` of `train <../../reference/recipe-script-api.rst#train>`__
   * - Tasks that the model works on during the job
     - `Tasks`_
     - `register_tasks <../../reference/recipe-script-api.rst#register-tasks>`__, or gives
       ``{"benchmark": <name>}`` in ``sets``

Use the same chat template, thinking mode included, to serve the model and to train it. A message can hold images as
base64 ``data:`` URIs (JPEG, PNG, GIF or WebP) when the training backend trains on images. Otherwise Reef answers 400.

Imported records
----------------

To train on a target response, write it as the reply of a recorded call, and add a report that names the call. Two lines
of a file make one example:

.. code:: text

   {"agent_record_id": "sft-0001", "request_type": "inference", "payload": {"model": "served-model", "messages": [{"role": "user", "content": "What is 2 + 2?"}], "response": {"choices": [{"message": {"role": "assistant", "content": "4"}}]}}}
   {"agent_record_id": "sft-0001-report", "request_type": "report", "payload": {"score": 1.0, "references": ["sft-0001"]}}

Import the file (`file format <../../reference/http-api-records.rst#post-reef-records>`__):

.. code:: bash

   reef-client import records.jsonl --url http://127.0.0.1:8900 --scenario demo

The script reads these reports like any other. `minimal <../../../recipes/minimal/README.md>`__ trains on them with
``sft``, because their score is at least its ``min_score``.

Uploaded trajectories
---------------------

`Upload ATIF trajectories <../../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__ with
this ``metadata``. It puts them in the set ``tickets``, and assigns them to the scenario ``demo`` to train:

.. code:: text

   {"kind": "trajectory", "scenarios": {"demo": "train"}, "trajectory_sets": ["tickets"]}

The script then trains with ``reef.train(key=..., sets=["tickets"], objective="sft")``. Without the assignment, Reef
answers 400: the scenario does not hold the trajectories.

In each trajectory, the agent's steps train. These steps stay as context, and do not train:

- a step with ``is_copied_context: true``;
- a step whose call did not end normally: its ``metrics.extra.finish_reason`` is ``length``, ``max_tokens``,
  ``max_output_tokens``, ``model_context_window_exceeded``, ``stop_sequence`` (a stop string ended the reply, so the
  step stays as context and does not train an unsampled end-of-turn token), ``abort``, ``content_filter``,
  ``refusal``, ``error``, ``failed`` or ``cancelled``.

A step without a finish reason trains.

Tasks
-----

In a task job, an agent with the served model works on each Harbor task several times. The task's verifier scores each
attempt, and the job trains on the scored attempts. Two built-in algorithms take tasks: ``group_mean_baseline`` on
Tinker and ``slime_dataset`` on Slime. ``parameters`` of ``train`` says how the attempts run: ``rollout`` on Tinker
(`Train with Tinker <../production.rst#train-with-tinker>`__) and ``harbor`` on Slime
(`Task jobs on Slime <../../reference/configuration-training.rst#task-jobs-on-slime>`__).

One ``register_tasks`` call takes at most 1000 tasks and 32 MiB, packed. ``split="eval"`` keeps the tasks from ``src``,
so only the tests see them. An attempt whose verifier timed out has no score and does not train.

A script can also write the tasks itself. Check a new task before it trains: evaluate it with Harbor's ``oracle`` agent,
which must score 1, and with the ``nop`` agent, which does nothing and must score less. A task that fails either check
teaches nothing. `SPADE <../../../recipes/beta/spade/README.md>`__ and `continual environments
<../../../recipes/beta/continual_envs/README.md>`__ do this in their scripts.
