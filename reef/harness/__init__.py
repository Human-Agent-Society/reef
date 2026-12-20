"""The harness layer: a harness as a file tree, rendered for one agent, run, and read back.

The map, one subpackage per job:

``tree/``
    what a harness is: ``HarnessTree`` and ``TreePatch``, the checks of its
    files (``checks``, ``validate``), and how a tree renders for one adapter
    (``render``).
``adapters/``
    one directory per agent, the mapping only: an ``adapter.yaml`` (schema in
    ``descriptor``) that says what Reef may evolve and where the agent reads
    each file (kinds in ``parts``), where the agent keeps its directories,
    how it binds a model, and how it runs; and a ``render.py`` with its own
    render steps. pi, opencode, claude, codex, dsh, hermes, and native, the
    program Reef ships. Another distribution adds an adapter through the
    ``reef.harness_adapters`` entry point group.
``runs/``
    one headless run and its reading: launch on a rendered root through any
    ``reef.execution.sandbox`` executor (``run``), the adapter as the program that
    executor runs and its install (``vendor_install``), the model binding,
    and the trajectory readers.
``harbor/``
    Harbor, seen from a harness: one adapter's agent playing a Harbor task in
    the task's container (``agent``), and rollouts of Harbor tasks with any
    Harbor agent (``rollouts``).
``runners/``
    the program an adapter's ``binary`` points at when Reef ships it:
    ``native`` (the loop, its graph and the resident ``serve`` form).
``capture``
    the capture proxy between a harness and Reef: tags and receipts.
``run_calls``
    the recorder that gives each call that a capture proxy captures to the
    store of a run's calls (``reef.storage.scenario.record_items.RunCallStore``).
``gateway``
    the loopback gateway an agent process reaches its model and its tools
    through, which meters each call.
``sync``
    a harness between a client's machine and Reef: the file tree that serves a
    snapshot to a client, rendered for the scenario's adapter, and the import
    and merge of the client's files into a tree.

This package depends on core values, runtime and artifact contracts, and
sandbox execution, never on training, recipes, scenario coordination, or the
Reef server. The evolution loop is ``reef.train.harness_backend``; versioning
(staging, publishing, the commit history, recovery and activation) is Reef's
artifact stack (``reef.artifact``, ``reef.control.scenario``).
"""

from reef.harness.adapters.descriptor import AdapterDescriptor, ConfigTarget, DescriptorError
from reef.harness.adapters.descriptor_parser import load_descriptor
from reef.harness.runs.run import TaskResult, TaskRunError, TrajectoryKeepError, run_task
from reef.harness.runs.trajectory import TrajectoryError, read_opencode_session, read_pi_session
from reef.harness.tree import HarnessTree, RenderError, TreePatch, render_tree, validate_tree

__all__ = [
    "AdapterDescriptor",
    "ConfigTarget",
    "DescriptorError",
    "HarnessTree",
    "RenderError",
    "TaskResult",
    "TaskRunError",
    "TrajectoryError",
    "TrajectoryKeepError",
    "TreePatch",
    "load_descriptor",
    "read_opencode_session",
    "read_pi_session",
    "render_tree",
    "run_task",
    "validate_tree",
]
