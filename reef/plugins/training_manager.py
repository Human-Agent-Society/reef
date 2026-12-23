"""A training manager: what a scenario in ``auto`` mode trains, and when.

Control shows the manager one trainer's state, a ``ManagerView``, at an interval, and runs the actions that ``actions``
returns: ``Train`` files a training request, ``TrainFrom`` sets the training start, and ``Cancel`` cancels a job. Reef
checks each action when it runs, as it checks a person's request. ``training.manager`` in the deployment file names the
manager.

The base classes of this kind: ``TrainingManager``.
"""

from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference
from reef.train.manager import Cancel, ManagedJob, ManagerAction, ManagerView, Train, TrainFrom, TrainingManager

__all__ = [
    "Cancel",
    "ConfiguredPlugin",
    "ManagedJob",
    "ManagerAction",
    "ManagerView",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "Train",
    "TrainFrom",
    "TrainingManager",
]
