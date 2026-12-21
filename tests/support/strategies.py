"""Test-only adapters that wrap a plain function as a HarnessAlgorithm or a TaskScorer.

Reef takes harness evolution plugins as classes only. Tests keep their short
functions through these adapters. A method function takes the job's
``Workspace`` and ``Services`` and returns a ``TreePatch`` (which the adapter
applies to the workspace's tree) or ``None`` (the tree stays as the function
left it). It says what the job did with ``workspace.write_output``. A scorer function takes ``(task, result)``, and
``models`` too when its signature names it.
"""

import inspect

from reef.evaluation.harness.scoring import TaskScorer
from reef.train.harness_backend.contract import HarnessAlgorithm


def accepts(fn, name):
    parameters = inspect.signature(fn).parameters.values()
    return any(parameter.name == name or parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters)


class FunctionMethod(HarnessAlgorithm):
    """A method made of ``fn(workspace, services)``, the two parts of the method's job; a returned ``TreePatch``
    applies to the head tree."""

    def __init__(self, fn):
        self.fn = fn

    def run(self, job):
        workspace = job.workspace
        patch = self.fn(workspace, job.services)
        if patch is not None:
            workspace.write_tree(workspace.tree().apply(patch))


class FunctionScorer(TaskScorer):
    def __init__(self, fn):
        self.fn = fn

    def score(self, task, result):
        return self.fn(task, result)

    def score_with_models(self, task, result, models):
        if accepts(self.fn, "models"):
            return self.fn(task, result, models=models)
        return self.fn(task, result)


def resolve_method(value):
    return value if isinstance(value, HarnessAlgorithm) else FunctionMethod(value)


def resolve_task_scorer(value):
    return value if isinstance(value, TaskScorer) else FunctionScorer(value)
