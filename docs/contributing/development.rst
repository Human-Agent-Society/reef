Development
===========

This page sets up a checkout of Reef and checks your change before review. At the end you have a Python environment
that runs Reef's tests from your checkout. Use the
`codebase map <https://github.com/Human-Agent-Society/reef/blob/main/reef/README.md>`__ to find the owning package.

You need:

- Python 3.12 or newer, and ``uv``. CI uses 3.12.
- Git LFS, for the artifact and checkpoint tests.
- Node.js 22, only to check the documentation.
- A GPU only for work on Slime or on a real engine.

Setup
-----

Run these steps from the repository root. With an existing ``.venv``, skip step 2.

.. container:: steps

   #. Get the submodules, which include ``reef-client``:

      .. code:: bash

         git submodule update --init --recursive

   #. Create the environment:

      .. code:: bash

         uv venv --python 3.12

   #. Activate it, and install Reef, its development tools and ``reef-client``:

      .. code:: bash

         source .venv/bin/activate
         uv pip install -e ".[dev]" -e ./third_party/reef-client

   #. Install the Git hooks, which check each commit:

      .. code:: bash

         pre-commit install

   #. Run one test file to check the environment:

      .. code:: bash

         .venv/bin/python -m pytest tests/artifact/test_reef_artifacts.py -q

      The last line of the output says that every test passed, such as ``25 passed in 0.68s``.

For Slime work, use the supported environment in
`docker/README.md <https://github.com/Human-Agent-Society/reef/blob/main/docker/README.md>`__
and install its dependencies:

.. code:: bash

   uv pip install -e ".[slime]"
   uv pip install --no-deps --group runtime

The ``slime`` extra supplies adapter dependencies; ``runtime`` pins Slime.
Keep ``--no-deps`` to preserve the container's CUDA-compatible stack.

Checks
------

Activate ``.venv`` and start with the smallest test that exercises the change. Give pytest its file, as in the last
step of `Setup`_. The `test layout check
<https://github.com/Human-Agent-Society/reef/blob/main/.github/scripts/check_test_layout.py>`__ says which directory owns a behavior. Keep test files in ``tmp_path`` and allocate ports dynamically.

Use ``pytest -m property`` to run checks that exercise an invariant over generated inputs or an exhaustive set of
cases. For example, the packing checks in ``tests/train/test_step_scheduling.py`` verify that each rollout appears
exactly once, even when the token budget changes. Include the failing input in the assertion so it can be replayed.
Use ``-m integration`` for tests that combine components and ``-m acceptance`` for checks of user-visible behavior.
These markers select subsets of the suite. The full run also includes unmarked tests.

Before requesting review for Python changes, run:

.. code:: bash

   pre-commit run --all-files
   .venv/bin/python -m mypy
   GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null \
     .venv/bin/python -m pytest tests/ -n 8

The full suite runs on CPU. Install CPU Torch before PEFT and Tinker so they reuse it. The source suite also needs
Ray, Slime without its GPU dependencies, and the SDKs used by the offline tests. Follow the install steps of
``test-suites`` in the `CI workflow <https://github.com/Human-Agent-Society/reef/blob/main/.github/workflows/ci.yml>`__.
Run the Qwen3.5 vision checks in the separate environment shown there. Their Transformers version needs older
versions of Hugging Face Hub and Tokenizers.

Slime checkpoint recovery
~~~~~~~~~~~~~~~~~~~~~~~~~

Run the publication and storage tests with Ray in the CPU environment from `Checks`_.

.. code:: bash

   python -m pytest -n 0 -rs tests/slime_backend/test_checkpoint_publication.py tests/slime_backend/test_checkpoint_storage*.py

Interrupt a save at a named operation. Retry it with and without a saved job entry.
Check what the publisher received and what the journal recorded. If the saved start changed,
check that the export stays pending and that restoring the original start lets the retry finish.
The source CI job checks the publication results for skips and requires both retry paths to pass.

Generated pages
---------------

Scripts write some reference pages and the layer diagram from the code. Do not edit these by hand. The tests of
``tests/contributing/`` fail when one is out of date, and name the command that writes it again. Commit its output.

Integration checks
------------------

Hosted-provider tests under `tests/smoke/
<https://github.com/Human-Agent-Society/reef/tree/main/tests/smoke>`__
list their opt-in variables and credential requirements.
For real inference engines, follow `Test a serving runtime
<../developer-guide/production-interfaces.rst#serving-runtime>`__.
These checks require their own environments; the CPU suite does not validate
real engine behavior.

Documentation
-------------

Use Node.js 22. Run these commands from the repository root.

.. code:: bash

   cd docs/site
   npm ci
   npm run check:docs
   npm run lint
   npm run build

The checks validate links and documented contracts. Inspect changed pages
with ``npm run dev`` after editing their structure or layout.

When a check fails
------------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - You see
     - Do this
   * - A test fails only in the parallel run
     - Run it with ``-n 0``. Each test must pass alone and in any order.
   * - An import error for ``torch``, ``ray`` or ``slime``
     - Install the training packages (`Checks`_), or run only the test files of your change.
   * - A Git LFS test fails only on your machine
     - Set ``GIT_CONFIG_GLOBAL`` and ``GIT_CONFIG_SYSTEM`` to ``/dev/null``, as in `Checks`_.

Next, `find where your change belongs <codebase-structure.rst>`__, and open a pull request as `CONTRIBUTING.md
<https://github.com/Human-Agent-Society/reef/blob/main/CONTRIBUTING.md#make-a-pull-request>`__ says.
