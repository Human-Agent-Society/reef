"""Each older name of a public class still imports, from where it imported, as the same class, and warns.

A rename keeps the older name importable, so that a recipe, a deployment file or a plugin reference that names it
keeps working. The compatibility policy (docs/contributing/development.rst) says how long an older name stays; the
warning names the release in which it goes.
"""

from __future__ import annotations

import importlib

import pytest

#: (module, older name, new name): the older name and the new one are the same object of that module.
OLDER_NAMES = [
    ("reef", "ReportBase", "Report"),
    ("reef.core", "ReportBase", "Report"),
    ("reef.core.reports", "ReportBase", "Report"),
    ("reef.core.reports.base", "ReportBase", "Report"),
    ("reef", "Sample2Job", "Jobs"),
    ("reef.train", "Sample2Job", "Jobs"),
    ("reef.train.sample2job", "Sample2Job", "Jobs"),
    ("reef.train.sample2job", "Sample2JobSettings", "JobsSettings"),
    ("reef.samples", "Record2Sample", "Samples"),
    ("reef.train.objectives", "Algorithm", "WeightAlgorithm"),
    ("reef.train.objectives", "BackendAlgorithm", "WeightAlgorithm"),
    ("reef.train.tinker_backend.losses", "TinkerLoss", "TinkerAlgorithm"),
    ("reef.train.harness_backend", "Method", "HarnessAlgorithm"),
    ("reef.train.harness_backend", "MethodJob", "HarnessJob"),
    ("reef.train.harness_backend.contract", "Method", "HarnessAlgorithm"),
    ("reef.train.harness_backend.contract", "MethodJob", "HarnessJob"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("module", "older", "new"), OLDER_NAMES, ids=lambda value: str(value))
def test_an_older_name_is_the_same_class_as_its_new_name(module: str, older: str, new: str) -> None:
    imported = importlib.import_module(module)
    with pytest.warns(
        DeprecationWarning, match=rf"{module}\.{older} is renamed {new}; the older name goes away in Reef"
    ):
        value = getattr(imported, older)
    assert value is getattr(imported, new)
    # The older name is not a public name of the module.
    assert older not in getattr(imported, "__all__", ())
