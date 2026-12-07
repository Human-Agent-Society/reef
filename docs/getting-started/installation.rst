Install Reef on a laptop or GPU server
======================================

This page installs Reef. Install Reef from a checkout to run a Reef server, build the GPU image to train weights with
Slime, or install the client only to call a Reef server from your agent.

- **You will:** have ``reef serve``, the Reef GPU image, or ``reef-client`` ready to run.
- **You need:**

  - For the Reef server: Python 3.12 or newer, `uv <https://docs.astral.sh/uv/>`__, and Git LFS. The default artifact
    repository uses Git LFS.
  - For the GPU image: Docker with GPU access (``docker run --gpus``), and the GPUs that your example names. The
    example of `Use Reef <../user-guide/use-reef.rst>`__ needs two GPUs.
  - For the client only: Python 3.10 or newer.

.. list-table::
   :header-rows: 1

   * - You want to
     - Install
   * - Run a Reef server on a host without GPUs, or train on Tinker
     - `Reef on a laptop <#install-reef-on-a-laptop>`__
   * - Train weights with Slime on your GPUs
     - `The GPU image <#build-the-gpu-image-for-weight-training>`__
   * - Send calls and reports to a Reef server that runs elsewhere
     - `The client only <#install-the-client-only>`__

Install Reef on a laptop
------------------------

Install Reef from a checkout, in a virtual environment with Python 3.12. ``uv`` downloads Python 3.12 if the host
does not have it:

.. code:: bash

   git lfs install
   git clone https://github.com/Human-Agent-Society/reef.git
   cd reef
   uv venv --python 3.12
   source .venv/bin/activate
   uv pip install -e .

To check the install, run ``reef serve --help``.

- Activate the environment (``source .venv/bin/activate``) in each new terminal that runs ``reef`` or ``python``.
- To train on Tinker, also install its extra: ``uv pip install -e '.[tinker]'``. The extra installs PyTorch, a large
  download: on Linux, PyTorch brings its CUDA libraries, several GB.
- The guides run the recipes and examples of the checkout. The PyPI release, ``uv pip install reef-infra``, predates
  these docs and has no examples.

Build the GPU image for weight training
---------------------------------------

Slime training runs inside the Reef GPU image. This is the one supported setup for Slime. The image holds Slime,
SGLang, Megatron and Ray at the versions that Reef pins, and Reef installed from the checkout.

From the checkout root, build the image:

.. code:: bash

   docker build -f docker/Dockerfile.reef -t reef .

To check the build, run ``docker image ls reef``.

Start a shell in the image, from the checkout root:

.. code:: bash

   mkdir -p ~/models
   docker run --gpus all --network host --ipc host --shm-size 32g -it --name reef-gpu \
     -v ~/models:/root/models \
     -v "$PWD":/workspace/Reef \
     reef bash

- ``--network host`` lets Reef, the inference engine and Ray reach each other on ``127.0.0.1``. ``--ipc host
  --shm-size 32g`` gives the training stack its shared memory.
- The image installs Reef from ``/workspace/Reef``, so the mounted checkout is the code that runs.
- ``~/models`` of the host is ``/root/models`` in the image: the ``~/models`` that the example deployment files name.
- Run every ``reef`` and ``python`` command of the guides in this shell. The image needs no virtual environment.
- When a guide says "in a second terminal", open a second shell in the same container:
  ``docker exec -it reef-gpu bash``.

In the image's shell, download the model, such as the model of `Use Reef <../user-guide/use-reef.rst>`__. The image has the
``hf`` command, so the host needs only Docker. The model lands in ``~/models`` of the host:

.. code:: bash

   hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir /root/models/Qwen2.5-1.5B-Instruct

The `GPU image notes <../../docker/README.md>`__ explain the image's patches and build options. The `development
guide <../contributing/development.rst#setup>`__ sets up a checkout for changes to Reef.

Install the client only
-----------------------

``reef-client`` has no dependencies, and needs Python 3.10 or newer. Install it in the Python environment of your
agent:

.. code:: bash

   pip install reef-client

To check the install, run ``reef-client harness --help``.

Next step
---------

- `Quickstart <quickstart.rst>`__: record a model call and a report, with no GPU.
- `Use Reef <../user-guide/use-reef.rst>`__: train a new version and serve it.
- `Connect an agent <../user-guide/connect-an-agent.rst>`__: record your agent's calls and feedback.
