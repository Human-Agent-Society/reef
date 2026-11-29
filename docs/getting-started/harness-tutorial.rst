Tutorial: evolve your agent's harness
=====================================

You will
--------

Run the coding agent pi through Reef, grade a session, and let Reef rewrite pi's ``rules.md`` from the grade.
At the end, pi runs with the rules that Reef kept.

Before you start
----------------

- A `Reef checkout <installation.rst#install-the-service-on-a-laptop>`__, Node.js with npm, and ``jq``.
- An API key for a model with tool-call support.

Steps
-----

.. container:: steps

   #. **Start Reef.** From the repository root, run:

      .. code:: bash

         export REEF_UPSTREAM_URL=https://api.moonshot.ai   # without /v1
         export REEF_UPSTREAM_MODEL=kimi-k2.6
         export REEF_UPSTREAM_API_KEY=sk-...
         reef serve -c tutorials/evolve-your-harness/configs/deployment.yaml

      When Reef is ready, ``curl http://127.0.0.1:8901/healthz`` answers ``{"ok": true}``.

   #. **Connect your machine.** Clients of one scenario share one harness.

      .. code:: bash

         export SCENARIO=my-agent
         reef-client harness connect $SCENARIO --reef http://127.0.0.1:8901

      ``connect`` installs pi if it is missing and makes ``pi`` run through Reef.
      For a token, it reads ``REEF_TOKEN`` or asks.

   #. **Run a session.** In a new terminal, run ``pi``, give it a task, then exit.
      Reef records each model call. The client sends file changes back to Reef.

   #. **Grade the session.** In the terminal with ``SCENARIO``, report 0 (failure) or 1 (success)
      on the last recorded call. Run it right after the session, with no other client active.

      .. code:: bash

         (
           set -e
           RECORDS="http://127.0.0.1:8901/reef/scenarios/$SCENARIO/records?request_type=inference&limit=100"
           AFTER=0
           while [ "$AFTER" != null ]; do
             PAGE=$(curl -fsS "$RECORDS&after_sequence=$AFTER")
             AFTER=$(jq '.next_after_sequence' <<< "$PAGE")
           done
           LAST=$(jq -er '.records[-1].agent_record_id' <<< "$PAGE")
           curl -fsS -X POST http://127.0.0.1:8901/reef/report \
             -H "x-reef-scenario: $SCENARIO" -H "Content-Type: application/json" \
             -d "$(jq -n --arg id "$LAST" '{references: [$id], score: 0, feedback: "the test did not run"}')"
         )

      With a token, add ``-H "Authorization: Bearer $REEF_TOKEN"`` to each ``curl``.
      An API client reads the receipt from the ``x-reef-agent-record-id`` response header.

   #. **See what Reef did.** A score below 1 makes the method rewrite ``rules.md``. Reef runs the new and
      the current rules on the evaluation tasks, and keeps the new rules if they win more task pairs than they lose.
      A score of 1 changes nothing.

      .. code:: bash

         curl -s -H "x-reef-scenario: $SCENARIO" http://127.0.0.1:8901/reef/harness/artifacts

      Each step has a page at ``/reef/harness/artifacts/<step>/page``. The next ``pi`` session uses the kept rules.
      A code change, such as a pi extension, serves only after you
      `activate it <../user-guide/evolve-your-harness.rst#activate-an-inactive-artifact>`__.

   #. **Edit the rules yourself.** Edit ``~/.local/share/reef-client/harness/my-agent/plugin/rules.md``,
      then run ``reef-client harness sync``. Sync merges edits to different lines. It refuses when you and Reef
      changed the same lines, or the same code file: fix the file and sync again, or drop your edits with ``sync --discard``.

What you built
--------------

A pi install on a harness that Reef evolves from your grades. ``reef-client harness disconnect`` removes it.

Next
----

- `Evolve your harness <../user-guide/evolve-your-harness.rst>`__: other agents, offline tasks and publication policies.
- `How the loop works <../concepts/core-loop.rst>`__.
