Executors
=========

An executor starts an ordered group of workers, calls their methods, checks their health and shuts them down.
Reef runs the processes that ``reef serve`` starts, Slime training workers, serving engines and harness evaluation
workers on executors.
The built-in executors are ``uni`` (in process), ``mp`` (spawned processes) and ``ray`` (Ray actors);
``auto`` runs locally unless cluster options or placement need Ray.

See also: `Production interfaces <production-interfaces.rst#more-plug-points>`__, for the other plug points of a
deployment.

What you implement
------------------

Executor
~~~~~~~~

- **Hook:** an ``Executor`` subclass (``_init_executor``, ``rpc``, ``collective_rpc``, ``check_health``, ``shutdown``),
  or a ``SubmittingExecutor`` subclass (``_submit``, ``_submit_all``). Report a terminal failure with ``_fail``.
- **Called by:** ``reef serve`` for each process it starts, and the training and inference services
  (`Services <../reference/services.rst>`__).
- **Selected by:** ``execution.<role>.backend`` or an ``executors`` profile, as ``package.module:ClassName``
  (`Executors <../reference/configuration-settings.rst#executors>`__). For Slime, also ``training.options.reef-executor-backend``.
- **Contract:** `base.py <../../reef/execution/executor/base.py>`__.

A minimal example
-----------------

.. code:: python

   from reef.execution.executor import Executor, ExecutorLaunch, WorkerSpec, resolve


   class Counter:
       def __init__(self, rank):
           self.rank = rank
           self.value = 0

       def increment(self, amount):
           self.value += amount
           return self.rank, self.value


   if __name__ == "__main__":
       executor = Executor.create(ExecutorLaunch(
           workers=tuple(WorkerSpec(Counter, args=(rank,)) for rank in range(2)),
       ))
       try:
           pending = executor.collective_rpc("increment", args=(3,), non_block=True)
           print(resolve(pending, timeout=10))  # [(0, 3), (1, 3)]
       finally:
           executor.shutdown()

``mp`` spawns processes: keep the ``__main__`` guard, and make workers and arguments picklable.

Rules
-----

- Never retry a call. A timeout neither cancels nor retries the work.
- A terminal failure refuses new work, fails waits with ``ExecutorFailedError`` and stops the owned workers; nothing is rebuilt or replayed.
  A method error or a timeout is not terminal. A failure listener must not block or call ``shutdown``.
- ``shutdown`` stops only owned workers. Never signal a remote process ID locally.
- A local GPU request cannot exceed the host's GPUs, and a device mask reserves nothing. Use Ray for clusters and fractional GPUs.
- A connection failure never falls back to local execution.
- Workers of the processes that ``reef serve`` starts keep the ``ProcessWorker`` methods; inference workers keep the
  `engine-control methods <../../reef/inference/engine_control.py>`__.
- Slime needs Ray GPU workers: ``uni`` and ``mp`` are refused, and a custom executor keeps the rank order.

Test it
-------

Run `tests/execution/ <../../tests/execution>`__, then check remote and GPU behavior on the real cluster.
