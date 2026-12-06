Install Reef on a laptop or GPU server
======================================

This page installs Reef. Install the full package to run a Reef server, the GPU image to train weights, or the
client only to call a Reef server from your agent.

- **You will:** have ``reef serve``, the Reef GPU image, or ``reef-client`` ready to run.
- **You need:** Python 3.12 or newer. The Reef server also needs Git LFS for its default artifact repository.

.. list-table::
   :header-rows: 1

   * - You want to
     - Install
   * - Run a Reef server on a host without GPUs
     - `Reef on a laptop <#install-reef-on-a-laptop>`__
   * - Train weights with Slime on your GPUs
     - `The GPU image <#build-the-gpu-image-for-weight-training>`__
   * - Send calls and reports to a Reef server that runs elsewhere
     - `The client only <#install-the-client-only>`__

Install Reef on a laptop
------------------------

.. code:: bash

   git lfs install
   pip install reef-infra

For the bundled recipes and tutorials, install a checkout instead:

.. code:: bash

   git clone https://github.com/Human-Agent-Society/reef.git
   cd reef
   pip install -e .

To check the install, run ``reef serve --help``.

Build the GPU image for weight training
---------------------------------------

The image holds Slime and SGLang. From the checkout root, run:

.. code:: bash

   docker build -f docker/Dockerfile.reef -t reef .

To check the build, run ``docker image ls reef``.

- To start the image, see the `GPU setup <../../docker/README.md>`__.
- To install Reef from source inside it, see the `development guide <../contributing/development.rst#setup>`__.

Install the client only
-----------------------

.. code:: bash

   pip install reef-client

To check the install, run ``reef-client harness --help``.

Next step
---------

`Connect an agent <../user-guide/connect-an-agent.rst>`__ records your agent's calls and feedback.
