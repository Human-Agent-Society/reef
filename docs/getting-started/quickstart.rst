Quickstart: your first record in five minutes
=============================================

Run Reef on a laptop, send it one model call and one report, and read what it recorded. You need no GPU.

- **You will:** see Reef store a model call and your feedback on it, linked by a receipt.
- **You need:** `uv <https://docs.astral.sh/uv/>`__, ``git-lfs``, and an OpenAI API key, or
  `Ollama <https://ollama.com>`__ with a model pulled. ``uv`` downloads Python 3.12 if the host does not have it.
- **Time:** about five minutes, most of it the install.

.. container:: steps

   #. Install Reef from a checkout, in a virtual environment with Python 3.12, and start it in front of OpenAI:

      .. code:: bash

         git lfs install
         git clone https://github.com/Human-Agent-Society/reef.git && cd reef
         uv venv --python 3.12
         source .venv/bin/activate
         uv pip install -e .
         export REEF_TOKEN=reef-local REEF_UPSTREAM_API_KEY=sk-...   # your OpenAI key
         reef serve --model openai/gpt-4o-mini

      With Ollama, run ``reef serve --model ollama/<model>`` instead; it needs no key. ``reef serve`` stays in the
      foreground. Run the next steps in a second terminal, with the same ``REEF_TOKEN``.
      `Install Reef <installation.rst#install-reef-on-a-laptop>`__ gives the other install options.

   #. Create a scenario, ``hello``. A scenario keeps the records of one workload:

      .. code:: bash

         curl http://127.0.0.1:8900/reef/scenarios -H "Authorization: Bearer $REEF_TOKEN" \
           -H "content-type: application/json" -d '{"name": "hello"}'

   #. Call the model through Reef. The request is an ordinary OpenAI chat request, plus the header
      ``x-reef-scenario``:

      .. code:: bash

         curl -i http://127.0.0.1:8900/v1/chat/completions -H "Authorization: Bearer $REEF_TOKEN" \
           -H "x-reef-scenario: hello" -H "content-type: application/json" \
           -d '{"model": "active", "messages": [{"role": "user", "content": "Say: reef is ready"}]}'

      If the answer is ``"type": "inference_starting"``, the new scenario is not ready yet: wait a second and send
      the call again. The response is the model's answer. Its header ``x-reef-agent-record-id`` is the **receipt** of
      the call:

      .. code:: text

         x-reef-artifact-id: artifact:dda988c4d9fe435fb3cb4467c8ae67ee
         x-reef-agent-record-id: b6eaa1721368498aa363f062b38991c2

   #. Report how the call went. Put your receipt in ``references``:

      .. code:: bash

         curl http://127.0.0.1:8900/reef/report -H "Authorization: Bearer $REEF_TOKEN" \
           -H "x-reef-scenario: hello" -H "content-type: application/json" \
           -d '{"score": 1.0, "references": ["<your receipt>"]}'

   #. Read what Reef recorded:

      .. code:: bash

         curl http://127.0.0.1:8900/reef/scenarios/hello/records -H "Authorization: Bearer $REEF_TOKEN"

      You see two records: the call (``"request_type": "inference"``) and your report (``"request_type":
      "report"``, ``"score": 1.0``), whose ``references`` holds the receipt of the call.

What you did
------------

You put Reef between a client and its model. Reef stored the call as a record and gave you its receipt. You sent a
report on the call, and Reef linked it to the call by the receipt. These pairs of calls and reports are what Reef
learns from.

The scenario has no recipe yet, so Reef trains nothing. A **recipe** decides how a scenario learns from its reports.
`How Reef works <concepts.rst>`__ explains the recipe and the rest of the model in five minutes.

Next
----

- `How Reef works <concepts.rst>`__: the five ideas, and which file sets what.
- `Connect an agent <../user-guide/connect-an-agent.rst>`__: point Claude Code, Codex, OpenCode or your own agent at
  Reef.
- `Use Reef <../user-guide/use-reef.rst>`__: mount a recipe and watch Reef train and serve a new version (two GPUs or
  a Tinker key).
- `Evolve a harness <../user-guide/evolve-your-harness.rst>`__: improve an agent's rules and skills with only a model
  API.
