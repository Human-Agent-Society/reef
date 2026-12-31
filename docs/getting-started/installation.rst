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

To check the install, run ``reef --version``. It prints the installed version.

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
     -v "$PWD":/workspace/Reef -w /workspace/Reef \
     reef bash

To run a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__, as `Use Reef <../user-guide/use-reef.rst>`__
does, start the shell with the command of `Run recipe rounds from the image <#run-recipe-rounds-from-the-image>`__
instead. It gives the shell access to the host's Docker.

- ``--network host`` lets Reef, the inference engine and Ray reach each other on ``127.0.0.1``. ``--ipc host
  --shm-size 32g`` gives the training stack its shared memory.
- The image installs Reef from ``/workspace/Reef``, so the mounted checkout is the code that runs.
- ``~/models`` of the host is ``/root/models`` in the image: the ``~/models`` that some examples name.
- Run every ``reef`` and ``python`` command of the guides in this shell. The image needs no virtual environment.
- When a guide says "in a second terminal", open a second shell in the same container:
  ``docker exec -it reef-gpu bash``.
- When you leave the first shell, the container stops. To go back to it, run ``docker start -ai reef-gpu``.

Reef downloads the model of `Use Reef <../user-guide/use-reef.rst>`__ itself. For an example that reads its model from
``~/models``, such as `SDFT's <../../recipes/sdft/README.md>`__, download the model in the image's shell. It lands in
``~/models`` of the host:

.. code:: bash

   hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct

Run recipe rounds from the image
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reef runs each round of a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__ in a Docker container of
its own. From the image's shell, it starts these containers with the host's Docker. Start the shell with two more
mounts, from the checkout root:

.. code:: bash

   mkdir -p ~/models
   docker run --gpus all --network host --ipc host --shm-size 32g -it --name reef-gpu \
     -v ~/models:/root/models \
     -v "$PWD":/workspace/Reef \
     -v "$PWD":"$PWD" -w "$PWD" \
     -v /var/run/docker.sock:/var/run/docker.sock \
     reef bash

The Docker socket gives every process in this container full control of the host's Docker. Use this command only to run
recipe directories, and run nothing in the container that you do not trust. Only ``reef serve`` needs the socket. Run
agents and other clients on the host or in a container of the first command: they need only the address of Reef and
its token.

The rounds need three things:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - What
     - How
   * - The ``docker`` command
     - Run ``docker compose version`` in the image's shell. If it fails, install the Docker command line and its
       Compose plugin there (`Docker's instructions <https://docs.docker.com/engine/install/ubuntu/>`__).
   * - The same paths
     - The host's Docker reads the files of a round, and of the trials of an evaluation, at the path that Reef gives.
       So the command also mounts the checkout at its host path. Keep the state of a deployment below it,
       such as in ``$PWD/work/minimal``.
   * - The address of Reef
     - On Linux, a container does not reach a Reef that listens on ``127.0.0.1``. The `README of minimal
       <../../recipes/minimal/README.md#run-the-example>`__ gives the two flags of ``reef serve`` for this, and makes
       the random token that they need.

More about the image
~~~~~~~~~~~~~~~~~~~~

The `GPU image notes <../../docker/README.md>`__ explain the image's patches and build options. The `development
guide <../contributing/development.rst#setup>`__ sets up a checkout for changes to Reef.

Install the client only
-----------------------

``reef-client`` has no dependencies, and needs Python 3.10 or newer. Install it in the Python environment of your
agent:

.. code:: bash

   pip install reef-client

To check the install, run ``reef-client harness --help``.

If the install fails
--------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - You see
     - Do this
   * - ``reef: command not found``
     - Activate the environment in this terminal: ``source .venv/bin/activate``.
   * - ``git: 'lfs' is not a git command``
     - Install Git LFS: ``brew install git-lfs`` or ``apt install git-lfs``.
   * - ``docker run`` says that the name ``reef-gpu`` is in use
     - The container exists. To go back to it, run ``docker start -ai reef-gpu``. It keeps the mounts that it was
       created with.
   * - Recipe rounds cannot start their containers, or do not find their files
     - The container was created without the Docker socket or the checkout's host path. Leave its shell, remove it with
       ``docker rm reef-gpu``, and run the whole ``docker run`` command of `Run recipe rounds from the image
       <#run-recipe-rounds-from-the-image>`__.

Next step
---------

- `Quickstart <quickstart.rst>`__: record a model call and a report, with no GPU.
- `Use Reef <../user-guide/use-reef.rst>`__: train a new version and serve it.
- `Connect an agent <../user-guide/connect-an-agent.rst>`__: record your agent's calls and feedback.
