Troubleshoot a deployment
=========================

Use this page when a deployment fails: find the symptom, then apply its fix.

Before you start
----------------

Read the response body, ``/reef/status`` and the logs under ``reef.run-dir`` (default ``.reef/run/``).

Reef does not start
-------------------

``reef serve -c deploy.yaml --print-config`` shows each setting and its source. Flags override the file, and the file
reads environment variables only through ``${VAR}``. Paths are relative to the working directory. When readiness
fails, check model downloads, GPUs and ``inference.log``.

A request fails
---------------

- **401:** check the Bearer token. **404:** check the scenario and what it serves.
- **503 during startup:** poll ``/reef/scenarios/{scenario}/inference/status`` until ``state`` is ``ready``.
- **Other:** see the `inference errors <../reference/http-api-inference.rst#post-v1-chat-completions>`__; most provider 4xx pass through.

A report does not train
-----------------------

- **No job:** check ``job_data_ready`` and ``pipeline`` in the status, and whether the group is complete. Consumed or
  stale samples do not train again.
- **400:** the body names the failed check. **409:** send the same content again, or use another ``agent_record_id``.
- **Failed job:** read its traceback and check the recipe's loss flags.
- **Disk full:** see `checkpoint retention <operate.rst#set-the-checkpoint-cadence>`__; move files Reef does not own
  out of the checkpoint directory.
- **Work repeats after a restart:** only saved checkpoints keep progress.
- **Slime job fails after train-from:** the artifact is from another deployment, or retention deleted its checkpoint;
  start a `new deployment <operate.rst#train-from-an-artifact>`__ from the checkpoint.

A harness does not change
-------------------------

- A tie or an unchanged tree publishes nothing: read the step page. Check the model's tool-call support and the
  evaluation timeouts.
- **No receipts:** upgrade ``reef-client``. **No endpoint binding:** install with ``reef-client harness connect``.
- **Sync refuses:** fix the changed files and sync again, or drop them with ``sync --discard``.

Related
-------

`Operate a deployment <operate.rst>`__ and `Configure a deployment <../reference/configuration.rst>`__.
