Quickstart: serve inference and report feedback
===============================================

You will
--------

Put a local Reef server in front of a hosted model, send one request and grade the answer.
At the end, Reef holds the exchange and your report on it.

Before you start
----------------

Reef `installed on a laptop <installation.rst#install-reef-on-a-laptop>`__, and an OpenAI-compatible API key.

Steps
-----

.. container:: steps

   #. **Start Reef** in a first terminal:

      .. code:: bash

         export REEF_TOKEN=reef-local
         export REEF_UPSTREAM_API_KEY=sk-...
         reef serve --inference.upstream-url https://api.openai.com --inference.upstream-model gpt-4o

   #. **Create a scenario**, which holds one workload's records, in a second terminal:

      .. code:: bash

         REEF=http://127.0.0.1:8900
         AUTH='Authorization: Bearer reef-local'
         curl -fsS "$REEF/reef/scenarios" -H "$AUTH" -H 'Content-Type: application/json' \
           -d '{"name":"hello-reef"}'
         curl -fsS "$REEF/reef/scenarios/hello-reef/inference/status" -H "$AUTH"

      Repeat the status request until ``state`` is ``ready``. If it is ``failed``, ``error`` says why.

   #. **Send a request and grade the answer** with Python in the Reef environment:

      .. code:: python

         from reef_client import ReefClient

         client = ReefClient("http://127.0.0.1:8900", token="reef-local")
         body, receipt = client.inference_with_record(
             "hello-reef", "/v1/chat/completions",
             {"model": "gpt-4o", "messages": [{"role": "user", "content": "Reply with exactly: reef is ready"}]},
         )
         answer = body["choices"][0]["message"]["content"]
         score = float(answer.strip() == "reef is ready")
         report = client.report("hello-reef", {"score": score}, references=[receipt])
         print(report["agent_record_id"])

      The receipt is the ID of the recorded exchange; the report names it in ``references``.
      The script prints the report's ID.

What you built
--------------

A scenario with one exchange and one report that grades it. The default recipe only stores records, so nothing trains.
For the raw HTTP calls, see `Inference and feedback <../reference/http-api-inference.rst>`__.

Next
----

`Use Reef <../user-guide/use-reef.rst>`__ takes the same calls and reports through training, to a new version of
the model. Or `update a coding agent's rules <harness-tutorial.rst>`__, or read
`how the loop works <../concepts/core-loop.rst>`__.
