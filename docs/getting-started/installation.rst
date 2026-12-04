Install Reef on a laptop or GPU server
======================================

Install Reef on a laptop, build the GPU image to train weights, or install only the client.

Before you start
----------------

You need Python 3.12 or newer. The Reef server also needs Git LFS for its default artifact repository.

Install Reef on a laptop
------------------------

.. code:: bash

   git lfs install
   pip install reef-infra

For the bundled recipes and tutorials, install a checkout:

.. code:: bash

   git clone https://github.com/Human-Agent-Society/reef.git
   cd reef
   pip install -e .

To check it, run ``reef serve --help``.

Build the GPU image for weight training
---------------------------------------

The image holds Slime and SGLang. From the checkout root:

.. code:: bash

   docker build -f docker/Dockerfile.reef -t reef .

To check it, run ``docker image ls reef``. To start it, see the `GPU setup <../../docker/README.md>`__; to reinstall
from source inside it, the `development guide <../contributing/development.rst#setup>`__.

Install the client only
-----------------------

.. code:: bash

   pip install reef-client

To check it, run ``reef-client harness --help``.

Related
-------

`Quickstart <../user-guide/connect-an-agent.rst>`__.
